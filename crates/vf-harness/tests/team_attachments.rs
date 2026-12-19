//! Contracts for the blobs a person attaches to a team brief or a team post: they reach the
//! recipient models, outlive the upload pin while a post waits, and take part in idempotency.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};
use tokio::sync::Semaphore;
use vf_harness::builtin::{self, guard::PermissionMode};
use vf_harness::ext::BoxFuture;
use vf_harness::kernel::model::{
    Delta, Message, Model, ModelCatalog, ModelError, ModelMetadata, ModelRequest, ModelTurn,
    ToolCallReq,
};
use vf_harness::kernel::{
    Ack, Cursor, EventStream, HostInjection, KernelConfig, KernelError, SessionKernel, db,
};
use vf_harness_proto::events::{ContentPart, KernelCommand, RunPhase, ServerEvent, TeamPreset};
use vf_harness_proto::models::{Effort, ModelCatalogStatus, ModelSelection, ModelStatus};
use vf_harness_proto::team::TeamEvent;
use vf_harness_proto::tree::{NodeKind, OpId, SessionAddr};

const PNG: &[u8] = b"\x89PNG\r\n\x1a\nsynthetic chart bytes";
const VISION: &str = "Vision-1";
const TEXT: &str = "Text-1";

/// What a model saw in one request: the selected model and each user message as its text and
/// the bytes of its images.
type Seen = (Option<String>, Vec<(String, Vec<Vec<u8>>)>);

/// Records every request. Each call waits for a permit. The lead's first call on the vision
/// model starts a member on the text model when `spawn` is set, and every other call ends the
/// turn with `done`.
struct Recorder {
    catalog: ModelCatalog,
    permits: Arc<Semaphore>,
    spawn: bool,
    spawned: Mutex<bool>,
    seen: Mutex<Vec<Seen>>,
}

impl Recorder {
    fn new(permits: usize, spawn: bool) -> Arc<Self> {
        let catalog =
            ModelCatalog::new(vec![VISION.to_owned(), TEXT.to_owned()], |_| Vec::new()).unwrap();
        Arc::new(Self {
            catalog,
            permits: Arc::new(Semaphore::new(permits)),
            spawn,
            spawned: Mutex::new(false),
            seen: Mutex::new(Vec::new()),
        })
    }

    /// The user messages the requests on `model` carried, newest request last.
    fn users(&self, model: &str) -> Vec<Vec<(String, Vec<Vec<u8>>)>> {
        self.seen
            .lock()
            .unwrap()
            .iter()
            .filter(|(selected, _)| selected.as_deref() == Some(model))
            .map(|(_, users)| users.clone())
            .collect()
    }
}

impl Model for Recorder {
    fn family(&self) -> &str {
        "fixture"
    }

    fn catalog(&self) -> Option<&ModelCatalog> {
        Some(&self.catalog)
    }

    fn model_metadata(&self) -> BoxFuture<'_, Option<ModelMetadata>> {
        Box::pin(async { Some(metadata()) })
    }

    fn model_metadata_result(&self) -> BoxFuture<'_, Result<ModelMetadata, String>> {
        Box::pin(async { Ok(metadata()) })
    }

    fn complete<'a>(
        &'a self,
        req: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            self.permits.acquire().await.unwrap().forget();
            let selected = req
                .selection
                .as_ref()
                .map(|selection| selection.model.clone());
            let users = req
                .messages
                .iter()
                .filter_map(|message| match message {
                    Message::User { text, images, .. } => Some((
                        text.clone(),
                        images.iter().map(|image| image.data.to_vec()).collect(),
                    )),
                    _ => None,
                })
                .collect();
            self.seen.lock().unwrap().push((selected.clone(), users));
            let start = self.spawn
                && selected.as_deref() == Some(VISION)
                && !std::mem::replace(&mut *self.spawned.lock().unwrap(), true);
            if start {
                return Ok(ModelTurn {
                    tool_calls: vec![ToolCallReq {
                        call_id: "start-reader".to_owned(),
                        name: "start_member".to_owned(),
                        args: json!({
                            "name": "reader",
                            "brief": "wait for the chart",
                            "selection": { "model": TEXT }
                        }),
                        thought: None,
                    }],
                    ..ModelTurn::default()
                });
            }
            Ok(ModelTurn {
                text: "done".to_owned(),
                ..ModelTurn::default()
            })
        })
    }
}

/// The vision model reads images and the text model says it reads text only.
fn metadata() -> ModelMetadata {
    let status = |kinds: &[&str]| ModelStatus {
        input_modalities: Some(kinds.iter().map(|kind| (*kind).to_owned()).collect()),
        ..ModelStatus::default()
    };
    ModelMetadata {
        windows: BTreeMap::new(),
        status: ModelCatalogStatus {
            models: BTreeMap::from([
                (VISION.to_owned(), status(&["text", "image"])),
                (TEXT.to_owned(), status(&["text"])),
            ]),
            wired_limit_bytes: None,
            models_dir: None,
            config_path: None,
        },
    }
}

async fn kernel(dir: &Path, model: Arc<Recorder>) -> (SessionKernel, String) {
    let workspace = dir.join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let registry = Arc::new(vf_harness::ext::Registry::new(builtin::core_contributions(
        PermissionMode::FullAccess,
    )));
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: dir.join("data"),
        model,
        registry,
        streams: None,
        log_poll: None,
    })
    .unwrap();
    assert!(kernel.refresh_models().await.reachable);
    (kernel, workspace.to_string_lossy().into_owned())
}

fn blob(hash: &str) -> ContentPart {
    ContentPart::Blob {
        hash: hash.to_owned(),
        mime: "image/png".to_owned(),
    }
}

fn create(
    op: &str,
    workspace: &str,
    brief: &str,
    attachments: Vec<ContentPart>,
    session_uid: Option<String>,
) -> KernelCommand {
    KernelCommand::CreateTeam {
        op: OpId(op.to_owned()),
        workspace: workspace.to_owned(),
        preset: TeamPreset::WorkspaceWrite,
        brief: brief.to_owned(),
        selection: Some(ModelSelection {
            model: VISION.to_owned(),
            effort: Effort::Auto,
        }),
        session_uid,
        attachments,
    }
}

fn post(
    op: &str,
    team: i64,
    target: &str,
    body: &str,
    attachments: Vec<ContentPart>,
) -> KernelCommand {
    KernelCommand::Post {
        op: OpId(op.to_owned()),
        team,
        targets: vec![target.to_owned()],
        body: body.to_owned(),
        reply_to: None,
        needs_reply: false,
        selected_ids: Vec::new(),
        attachments,
    }
}

/// The team and the lead session a `CreateTeam` returned.
fn team_of(ack: &Ack) -> (i64, String) {
    let result = ack.result.as_ref().unwrap();
    (
        result["team"].as_i64().unwrap(),
        result["lead"].as_str().unwrap().to_owned(),
    )
}

fn main_branch(session: &str) -> SessionAddr {
    SessionAddr {
        session: session.to_owned(),
        branch: "main".to_owned(),
    }
}

/// The blobs of post `message` in the main feed of a team snapshot.
fn snapshot_blobs(kernel: &SessionKernel, team: i64, message: i64) -> Value {
    let view = serde_json::to_value(kernel.team_snapshot(team).unwrap()).unwrap();
    let entry = view["main"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["message"] == message)
        .cloned()
        .expect("the post is in the main feed");
    entry["blobs"].clone()
}

/// The blobs of post `message` in the team event that committed it.
async fn journal_blobs(kernel: &SessionKernel, team: i64, message: i64) -> Value {
    let mut stream = kernel.subscribe_team(team, 0).unwrap();
    while let Some(event) = stream.next().await {
        if let TeamEvent::Journal(event) = event
            && event.kind == "post"
            && event.subject["post"]["message"] == message
        {
            return event.subject["post"]["blobs"].clone();
        }
    }
    panic!("the team stream ended")
}

/// Reads the branch log until a run ends after a user node with blobs was committed.
async fn adopted_then_ended(events: &mut EventStream) {
    let mut adopted = false;
    loop {
        match events.next().await.expect("the event stream closed").ev {
            ServerEvent::NodeCommitted { node, .. }
                if node.kind == NodeKind::User && !node.blobs.is_empty() =>
            {
                adopted = true;
            }
            ServerEvent::RunState { phase, .. } if adopted && phase != RunPhase::Running => {
                assert_eq!(phase, RunPhase::Done);
                return;
            }
            _ => {}
        }
    }
}

fn delivery_status(dir: &Path, message: i64) -> String {
    db::open(&dir.join("data/harness.sqlite"))
        .unwrap()
        .query_row(
            "SELECT status FROM delivery WHERE message_id = ?1",
            [message],
            |row| row.get(0),
        )
        .unwrap()
}

#[tokio::test]
async fn brief_with_only_attachments_promotes_the_launchpad_and_reaches_the_lead() {
    let dir = tempfile::tempdir().unwrap();
    let model = Recorder::new(64, false);
    let (kernel, workspace) = kernel(dir.path(), model.clone()).await;
    let hash = kernel.blobs().put(PNG, "image/png").unwrap();
    let launchpad = kernel
        .open(workspace.clone().into(), HostInjection::default())
        .await
        .unwrap();
    let start = create(
        "start",
        &workspace,
        "",
        vec![blob(&hash)],
        Some(launchpad.session.clone()),
    );
    let ack = kernel.dispatch(start.clone()).await.unwrap();
    let (team, lead) = team_of(&ack);
    assert_eq!(lead, launchpad.session);
    let message = ack.result.as_ref().unwrap()["message"].as_i64().unwrap();
    let mut events = kernel
        .subscribe(&main_branch(&lead), Cursor::After(0))
        .unwrap();
    adopted_then_ended(&mut events).await;

    for blobs in [
        snapshot_blobs(&kernel, team, message),
        journal_blobs(&kernel, team, message).await,
    ] {
        assert_eq!(blobs.as_array().unwrap().len(), 1);
        assert_eq!(blobs[0]["content_hash"], hash.as_str());
        assert_eq!(blobs[0]["mime"], "image/png");
        assert_eq!(blobs[0]["slot"], "attachment:0");
    }
    let user = kernel
        .snapshot(&main_branch(&lead))
        .unwrap()
        .nodes
        .into_iter()
        .find(|node| node.kind == NodeKind::User)
        .unwrap();
    assert_eq!(user.blobs[0].content_hash, hash);
    assert_eq!(
        user.meta.unwrap()["content"],
        json!([{ "type": "text", "text": "" }, blob(&hash)])
    );
    // The promoted lead with its attached brief passes the archive check.
    assert!(!kernel.export_session(&lead).unwrap().is_empty());
    let users = model.users(VISION);
    assert!(
        users[0]
            .iter()
            .any(|(_, images)| images == &vec![PNG.to_vec()])
    );

    // A replay with the same blobs returns the team, and other blobs conflict.
    let replay = kernel.dispatch(start).await.unwrap();
    assert!(replay.duplicate);
    assert_eq!(replay.result, ack.result);
    let other = kernel.blobs().put(b"another image", "image/png").unwrap();
    for attachments in [
        Vec::new(),
        vec![blob(&other)],
        vec![blob(&hash), blob(&other)],
    ] {
        let changed = create(
            "start",
            &workspace,
            "",
            attachments,
            Some(launchpad.session.clone()),
        );
        assert!(matches!(
            kernel.dispatch(changed).await,
            Err(KernelError::Conflict(_))
        ));
    }
}

#[tokio::test]
async fn brief_with_text_and_attachments_reaches_the_lead_as_one_user_message() {
    let dir = tempfile::tempdir().unwrap();
    let model = Recorder::new(64, false);
    let (kernel, workspace) = kernel(dir.path(), model.clone()).await;
    let hash = kernel.blobs().put(PNG, "image/png").unwrap();
    let ack = kernel
        .dispatch(create(
            "start",
            &workspace,
            "explain the chart",
            vec![blob(&hash)],
            None,
        ))
        .await
        .unwrap();
    let (team, lead) = team_of(&ack);
    let message = ack.result.as_ref().unwrap()["message"].as_i64().unwrap();
    let mut events = kernel
        .subscribe(&main_branch(&lead), Cursor::After(0))
        .unwrap();
    adopted_then_ended(&mut events).await;
    assert_eq!(
        snapshot_blobs(&kernel, team, message)[0]["content_hash"],
        hash.as_str()
    );
    let users = model.users(VISION);
    assert!(users[0].iter().any(|(text, images)| {
        text.ends_with("explain the chart") && images == &vec![PNG.to_vec()]
    }));
}

#[tokio::test]
async fn post_to_a_busy_lead_keeps_its_blobs_through_garbage_collection_until_adoption() {
    let dir = tempfile::tempdir().unwrap();
    // No permits yet, so the lead's first model call stays open until the test adds some.
    let model = Recorder::new(0, false);
    let (kernel, workspace) = kernel(dir.path(), model.clone()).await;
    let ack = kernel
        .dispatch(create(
            "start",
            &workspace,
            "plan the release",
            Vec::new(),
            None,
        ))
        .await
        .unwrap();
    let (team, lead) = team_of(&ack);
    let mut events = kernel
        .subscribe(&main_branch(&lead), Cursor::After(0))
        .unwrap();

    // The brief opened the lead's first run, so a wake finds an active run and leaves the post
    // `delivered`. Nothing below yields to the driver before garbage collection, so the run
    // cannot adopt the post before the checks.
    let hash = kernel.blobs().put(PNG, "image/png").unwrap();
    let sent = kernel
        .dispatch(post(
            "chart",
            team,
            "lead",
            "see the chart",
            vec![blob(&hash)],
        ))
        .await
        .unwrap();
    let message = sent.result.as_ref().unwrap()["message"].as_i64().unwrap();
    assert_eq!(delivery_status(dir.path(), message), "delivered");
    let conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    conn.execute("UPDATE upload_pin SET expires_ms = 0", [])
        .unwrap();
    kernel.blobs().collect_garbage().unwrap();
    assert_eq!(delivery_status(dir.path(), message), "delivered");
    let (bytes, mime) = kernel
        .blobs()
        .get(&hash)
        .unwrap()
        .expect("the post keeps its blob");
    assert_eq!((bytes.as_slice(), mime.as_str()), (PNG, "image/png"));
    assert_eq!(
        snapshot_blobs(&kernel, team, message)[0]["content_hash"],
        hash.as_str()
    );

    // The lead adopts the post with its blob at its next step and the model sees the image.
    model.permits.add_permits(64);
    adopted_then_ended(&mut events).await;
    assert_eq!(delivery_status(dir.path(), message), "picked_up");
    let bound: (String, String) = conn
        .query_row(
            "SELECT b.slot, b.mime FROM node_blob b JOIN delivery d ON d.adopted_node = b.node_id
             WHERE d.message_id = ?1 AND lower(hex(b.content_hash)) = ?2",
            rusqlite::params![message, hash],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert_eq!(bound, ("attachment:0".to_owned(), "image/png".to_owned()));
    // The adopted user node passes the archive check.
    assert!(!kernel.export_session(&lead).unwrap().is_empty());
    let users = model.users(VISION);
    assert!(
        users
            .iter()
            .flatten()
            .any(|(text, images)| { text == "see the chart" && images == &vec![PNG.to_vec()] })
    );
}

#[tokio::test]
async fn post_to_everyone_gives_images_only_to_members_that_read_them() {
    let dir = tempfile::tempdir().unwrap();
    let model = Recorder::new(64, true);
    let (kernel, workspace) = kernel(dir.path(), model.clone()).await;
    let ack = kernel
        .dispatch(create(
            "start",
            &workspace,
            "start a reader",
            Vec::new(),
            None,
        ))
        .await
        .unwrap();
    let (team, lead) = team_of(&ack);
    let mut lead_events = kernel
        .subscribe(&main_branch(&lead), Cursor::After(0))
        .unwrap();
    loop {
        if let ServerEvent::RunState {
            phase: RunPhase::Done,
            ..
        } = lead_events
            .next()
            .await
            .expect("the event stream closed")
            .ev
        {
            break;
        }
    }
    let reader: String = db::open(&dir.path().join("data/harness.sqlite"))
        .unwrap()
        .query_row(
            "SELECT s.uid FROM member m JOIN session s ON s.id = m.session_id
             WHERE m.started_by IS NOT NULL",
            [],
            |row| row.get(0),
        )
        .unwrap();
    let mut reader_events = kernel
        .subscribe(&main_branch(&reader), Cursor::After(0))
        .unwrap();
    loop {
        if let ServerEvent::RunState {
            phase: RunPhase::Done,
            ..
        } = reader_events
            .next()
            .await
            .expect("the event stream closed")
            .ev
        {
            break;
        }
    }

    let hash = kernel.blobs().put(PNG, "image/png").unwrap();
    kernel
        .dispatch(post(
            "chart",
            team,
            "everyone",
            "look at this",
            vec![blob(&hash)],
        ))
        .await
        .unwrap();
    adopted_then_ended(&mut lead_events).await;
    adopted_then_ended(&mut reader_events).await;
    // A post of an image alone reaches both members too.
    kernel
        .dispatch(post("bare", team, "everyone", "", vec![blob(&hash)]))
        .await
        .unwrap();
    adopted_then_ended(&mut lead_events).await;
    adopted_then_ended(&mut reader_events).await;

    // Every request that carried a post shows the image to the vision model only, and the text
    // model reads a note in its place.
    let seen = |model_id: &str, body: &str| -> Vec<(String, Vec<Vec<u8>>)> {
        model
            .users(model_id)
            .into_iter()
            .flatten()
            .filter(|(text, _)| text == body || text.starts_with(&format!("{body}\n[")))
            .collect()
    };
    for body in ["look at this", ""] {
        let vision = seen(VISION, body);
        assert!(!vision.is_empty(), "{body:?}");
        assert!(
            vision
                .iter()
                .all(|(text, images)| text == body && images == &vec![PNG.to_vec()])
        );
    }
    let note = "[1 image omitted: model reads text only]";
    for (body, expected) in [
        ("look at this", format!("look at this\n{note}")),
        ("", note.to_owned()),
    ] {
        let text = seen(TEXT, body)
            .into_iter()
            .chain(seen(TEXT, note))
            .filter(|(text, _)| text == &expected)
            .collect::<Vec<_>>();
        assert!(!text.is_empty(), "{body:?}");
        assert!(text.iter().all(|(_, images)| images.is_empty()));
    }
}

#[tokio::test]
async fn post_attachments_are_checked_and_take_part_in_idempotency() {
    let dir = tempfile::tempdir().unwrap();
    let model = Recorder::new(64, false);
    let (kernel, workspace) = kernel(dir.path(), model.clone()).await;
    let ack = kernel
        .dispatch(create(
            "start",
            &workspace,
            "plan the release",
            Vec::new(),
            None,
        ))
        .await
        .unwrap();
    let (team, _) = team_of(&ack);
    let hash = kernel.blobs().put(PNG, "image/png").unwrap();
    let other = kernel.blobs().put(b"another image", "image/png").unwrap();

    // Only blobs this database holds can ride with a post, and a post needs some content.
    let text = ContentPart::Text {
        text: "inline".to_owned(),
    };
    let unknown = blob(&"0".repeat(64));
    for (body, attachments) in [
        ("see", vec![text.clone()]),
        ("", vec![text]),
        ("see", vec![unknown]),
        ("see", vec![blob("not-a-hash")]),
        (
            "see",
            vec![ContentPart::Blob {
                hash: hash.clone(),
                mime: String::new(),
            }],
        ),
        (
            "see",
            vec![ContentPart::Blob {
                hash: hash.clone(),
                mime: "image/png\n".to_owned(),
            }],
        ),
        ("  ", Vec::new()),
    ] {
        let result = kernel
            .dispatch(post("bad", team, "lead", body, attachments))
            .await;
        assert!(
            matches!(result, Err(KernelError::Invalid(_))),
            "{body:?}: {result:?}"
        );
    }
    let bad_brief = create(
        "bad-start",
        &workspace,
        "",
        vec![ContentPart::Text {
            text: "x".to_owned(),
        }],
        None,
    );
    assert!(matches!(
        kernel.dispatch(bad_brief).await,
        Err(KernelError::Invalid(_))
    ));
    let empty_brief = create("empty-start", &workspace, " ", Vec::new(), None);
    assert!(matches!(
        kernel.dispatch(empty_brief).await,
        Err(KernelError::Invalid(_))
    ));

    // A post of attachments alone commits, a replay returns it, and other blobs conflict.
    let first = kernel
        .dispatch(post("chart", team, "lead", "", vec![blob(&hash)]))
        .await
        .unwrap();
    assert!(!first.duplicate);
    let upper = blob(&hash.to_ascii_uppercase());
    let replay = kernel
        .dispatch(post("chart", team, "lead", "", vec![upper]))
        .await
        .unwrap();
    assert!(replay.duplicate);
    assert_eq!(replay.result, first.result);
    for (body, attachments) in [
        ("see", Vec::new()),
        ("", vec![blob(&other)]),
        ("", vec![blob(&hash), blob(&hash)]),
        (
            "",
            vec![ContentPart::Blob {
                hash: hash.clone(),
                mime: "image/jpeg".to_owned(),
            }],
        ),
    ] {
        let result = kernel
            .dispatch(post("chart", team, "lead", body, attachments))
            .await;
        assert!(
            matches!(result, Err(KernelError::Conflict(_))),
            "{result:?}"
        );
    }
}
