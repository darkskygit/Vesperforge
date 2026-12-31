#![cfg(any(target_os = "linux", target_os = "macos"))]

mod support;

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, atomic::{AtomicUsize, Ordering}};
use std::time::Duration;

use axum::{ServiceExt, body::{Body, to_bytes}, http::{Request, StatusCode}};
use serde_json::{Value, json};
use vf_harness::builtin::{self, guard::PermissionMode};
use vf_harness::ext::{BoxFuture, Registry, reload::{PluginHost, PluginPreview}, trust::TrustStore};
use vf_harness::kernel::{Cursor, HostInjection, KernelConfig, KernelError, SessionKernel, jobs::{BackendError, BackendImage, BackendJob, ImageAction, ImageBackend}, model::{Delta, Message, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq}};
use vf_harness_proto::events::{ApprovalDecision, ContentPart, KernelCommand, RunPhase, RunProgressStage, ServerEvent};
use vf_harness_proto::tree::{OpId, SessionAddr};

const ID: &str = "fixture.panel";
const MANIFEST: &str = r#"
id = "fixture.panel"
version = "1"
run = ["./worker"]
[service]
autostart = false
[capabilities]
state = true
tasks = ["vf.image"]
[capabilities.docs]
workspace = ["recipes"]
[[capabilities.tools]]
name = "ha_call_service"
description = "Run the ha_call_service fixture."
parameters = { type = "object", properties = {} }
class = "actuate"
confirm_domains = ["lock"]
[[capabilities.tools]]
name = "inspect"
description = "Run the inspect fixture."
parameters = { type = "object", properties = {} }
class = "read"
[[capabilities.tools]]
name = "publish"
description = "Run the publish fixture."
parameters = { type = "object", properties = {} }
class = "read"
[[capabilities.tools]]
name = "generate"
description = "Run the generate fixture."
parameters = { type = "object", properties = {} }
class = "write"
[[capabilities.tools]]
name = "costly"
description = "Run the costly fixture."
parameters = { type = "object", properties = {} }
class = "write"
costly = true
[[capabilities.tools]]
name = "erase"
description = "Run the erase fixture."
parameters = { type = "object", properties = {} }
class = "write"
confirm = true
"#;

const SERVICE: &str = r#"#!/bin/sh
set -eu
count=0
tick=0
reply() { printf '{"jsonrpc":"2.0","id":%s,"result":%s}\n' "$1" "$2"; }
while IFS= read -r line; do
    id=${line#*'"id":'}; id=${id%%,*}
    case "$line" in
        *'"service.init"'*|*'"service.ping"'*) reply "$id" '{"ok":true}' ;;
        *'"service.shutdown"'*) exit 0 ;;
        *'"fixture_undo":true'*)
            err=false; case "$line" in *'"fail":true'*) err=true;; esac
            reply "$id" "{\"content\":\"{\\\"done\\\":true,\\\"undo\\\":{\\\"args\\\":{}}}\",\"is_error\":$err,\"undo\":{\"label\":\"Updated\",\"tool\":\"generate\",\"args\":{\"level\":1}}}"
            ;;
        *'"name":"publish"'*)
            end=$((tick + 100))
            while [ "$tick" -lt "$end" ]; do
                tick=$((tick + 1))
                printf '{"jsonrpc":"2.0","method":"state.publish","params":{"entity_id":"e%s","state":%s}}\n' "$((tick % 3))" "$tick"
            done
            reply "$id" '{"content":"published"}'
            ;;
        *'"name":"ha_call_service"'*|*'"name":"inspect"'*)
            case "$line" in *'"name":"ha_call_service"'*) count=$((count + 1));; esac
            reply "$id" "{\"content\":\"$count\"}"
            ;;
        *'"name":"costly"'*) reply "$id" '{"content":"Audio review completed"}' ;;
        *'"name":"generate"'*)
            reply "$id" '{"content":"queued","task":{"service":"vf.image","idempotency_key":"fixture","endpoint_path":"/vf/v1/image-jobs","request":{}}}'
            ;;
    esac
done
"#;

#[derive(Default)]
struct Scripted {
    stages: Mutex<VecDeque<Value>>,
    queued: u64,
    model_calls: Arc<AtomicUsize>,
    offered: Arc<Mutex<Vec<String>>>,
    submitted: Arc<Mutex<Vec<Value>>>,
    distinct_images: bool,
    adapter_renamed: std::sync::atomic::AtomicBool,
    // A second image model joins the real-scale catalog.
    second_model: std::sync::atomic::AtomicBool,
    // One image model, 257 adapter files and square pixel sizes, as a real library has.
    real_scale: bool,
    create_pressure: std::sync::atomic::AtomicBool,
    // The catalog of `PRECISION_MODES`.
    precision: bool,
    // A process that has no image service, and how many cancel requests fail. An even count gets no
    // answer and an odd one the answer of another job.
    offline: bool,
    lost_cancels: AtomicUsize,
    // How many requests of any kind get no answer. The service still accepts such a submit.
    lost_replies: AtomicUsize,
    // How many jobs were submitted when each cancel request came.
    cancels: Mutex<Vec<usize>>,
}

const REAL_SCALE_MODEL: &str = "anima-turbo";
const REAL_SCALE_SECOND_MODEL: &str = "anima-xl";

/// The precision modes of `moss-image`: name, steps and sampler. `krea-2` has none.
const PRECISION_MODES: [(&str, u64, &str); 4] =
    [("exact", 50, "flow_euler"), ("auto", 50, "flow_euler"), ("fast", 30, "unipc"), ("veryfast", 15, "unipc")];

/// Pixels for a size request, rounded as the image backend rounds an aspect preset.
fn fixture_pixels(request: &Value) -> (u64, u64) {
    let size = &request["size"];
    if size["mode"] == "exact" {
        return (size["width"].as_u64().unwrap_or(1024), size["height"].as_u64().unwrap_or(1024));
    }
    let (num, den, side) = (size["num"].as_u64().unwrap_or(1), size["den"].as_u64().unwrap_or(1),
        size["max_side"].as_u64().unwrap_or(1024));
    if num >= den { (side, side * den / num) } else { (side * num / den, side) }
}

/// Steps and sampler a model with fixed sampling runs for a request.
fn fixture_sampling(request: &Value) -> (Value, Value) {
    let name = request["precision"].as_str().unwrap_or("auto");
    let mode = PRECISION_MODES.iter().find(|mode| mode.0 == name).unwrap();
    (json!(mode.1), json!(mode.2))
}

impl ImageBackend for &Scripted {
    fn endpoint(&self) -> &str { "fixture" }

    fn models(&self) -> BoxFuture<'_, Result<Value, BackendError>> {
        if self.precision {
            let modes: Vec<_> = PRECISION_MODES.iter().map(|&(name, steps, sampler)|
                json!({"name":name,"steps":steps,"sampler":sampler,"preview":false})).collect();
            let image = |id: &str, name: &str, precision: Value| json!({"id":id,"display_name":name,"kind":"image",
                "default":id == "moss-image","family":"full","image_capabilities":{
                    "operations":["generate"],"steps":{"default":50,"min":50,"max":50,"fixed":50},
                    "cfg":{"default":3,"min":3,"max":3,"fixed":3},"samplers":["flow_euler"],"precision":precision,
                    "aspect_presets":["1:1","4:3","3:4","16:9","9:16"],"size_multiple":16,
                    "supports_negative_prompt":true,"supports_loras":false,"weights_digest":"fixture-weights"
                }});
            let models = json!([
                image("moss-image", "MOSS-Image", json!({"default":"auto","modes":modes})),
                image("krea-2", "Krea 2", Value::Null),
                {"id":"upscale-2x","name":"2x","kind":"upscale","image_capabilities":{"operations":["upscale"],"native_scale":2}}
            ]);
            return Box::pin(async move { Ok(models) });
        }
        if self.real_scale {
            let image = |id: &str, default: bool| json!({"id":id,"kind":"image","default":default,"family":"full",
                "image_capabilities":{
                    "operations":["generate"],"steps":{"default":28,"min":1,"max":50},
                    "cfg":{"default":1,"min":0,"max":15},"samplers":["euler","er_sde"],
                    "aspect_presets":["1:1","4:3","3:4","16:9","9:16"],"size_multiple":16,
                    "supports_negative_prompt":true,"supports_loras":true,"weights_digest":"fixture-weights"
                }});
            let mut models = vec![image(REAL_SCALE_MODEL, true)];
            if self.second_model.load(Ordering::Relaxed) { models.push(image(REAL_SCALE_SECOND_MODEL, false)); }
            if self.create_pressure.load(Ordering::Relaxed) { models.push(json!({"id":"moss-offline","display_name":"MOSS-Image","kind":"image","family":"full"})); }
            models.push(json!({"id":"upscale-model","kind":"upscale","image_capabilities":{"operations":["upscale"]}}));
            return Box::pin(async move { Ok(Value::Array(models)) });
        }
        Box::pin(async { Ok(json!([
            {"id":"image-model","kind":"image","default":true,"family":"full","image_capabilities":{
                "operations":["generate"],"steps":{"default":24,"min":1,"max":50},
                "cfg":{"default":4,"min":0,"max":15},"samplers":["euler","er_sde"],
                "supports_negative_prompt":true,"supports_loras":true,"weights_digest":"fixture-weights"
            }},
            {"id":"fixed-model","kind":"image","family":"fixed","image_capabilities":{
                "operations":["generate"],"steps":{"default":8,"min":8,"max":8,"fixed":8},
                "cfg":null,"samplers":["pdd"],"supports_negative_prompt":false,
                "supports_loras":false,"weights_digest":"fixed-weights"
            }},
            {"id":"upscale-model","kind":"upscale","image_capabilities":{"operations":["upscale"]}}
        ])) })
    }

    fn loras<'a>(&'a self, model: Option<&'a str>) -> BoxFuture<'a, Result<Value, BackendError>> {
        Box::pin(async move {
            if self.real_scale {
                let mut files: Vec<_> = (0..256).map(|index| json!({
                    "name":format!("catalog-{index:03}.safetensors"),"model":model,"sha256":format!("catalog-{index:03}"),
                })).collect();
                files.push(json!({"name":"r12-style.safetensors","model":model,"sha256":"r12-style","recommended_scale":0.9,"trigger_words":["harbor light"]}));
                return Ok(Value::Array(files));
            }
            let file = if self.adapter_renamed.load(std::sync::atomic::Ordering::Relaxed) {
                "fixture-renamed.safetensors"
            } else {
                "fixture.safetensors"
            };
            Ok(json!([{"name":file,"model":model,"sha256":"fixture-adapter","trigger_words":["window light"]}]))
        })
    }

    fn plan<'a>(&'a self, request: &'a Value) -> BoxFuture<'a, Result<Value, BackendError>> {
        Box::pin(async move { Ok(if request["model"] == "moss-offline" {
            json!({"valid":false,"request":request,"issues":[
                {"severity":"error","pointer":"/model","message":"Model 'MOSS-Image' is offline"},
                {"severity":"warning","pointer":"/prompt","message":"The prompt exceeds the model limit","kept_byte_len":90}
            ],"effective":{"width":896,"height":1152,"steps":28,"prompt_tokens":512,"max_prompt_tokens":512}})
        } else if self.real_scale {
            let (width, height) = fixture_pixels(request);
            let steps = if self.precision { fixture_sampling(request).0 } else { request.get("steps").cloned().unwrap_or(json!(28)) };
            json!({"valid":true,"request":request,"issues":[],
                "effective":{"width":width,"height":height,"steps":steps,"prompt_tokens":42},
                "estimated_memory":{"peak_bytes":9800000000u64}})
        } else if request["steps"] == 99 {
            json!({"valid":false,"request":request,"issues":[{"severity":"error","pointer":"/steps",
                "message":"This model accepts at most 50 steps"}]})
        } else {
            json!({"valid":true,"peak_bytes":42,"request":request,"issues":[],
                "effective":{"width":896,"height":1152,"prompt_tokens":30},
                "estimated_memory":{"peak_bytes":1200000000u64}})
        }) })
    }

    fn job<'a>(&'a self, action: ImageAction<'a>) -> BoxFuture<'a, Result<BackendJob, BackendError>> {
        Box::pin(async move {
            if self.lost_replies.try_update(Ordering::Relaxed, Ordering::Relaxed, |left| left.checked_sub(1)).is_ok() {
                if let ImageAction::Submit(request) = action { self.submitted.lock().unwrap().push(request.clone()); }
                return Err(BackendError::Retry);
            }
            let value = match action {
                ImageAction::Submit(request) => {
                    let mut requests = self.submitted.lock().unwrap();
                    requests.push(request.clone());
                    let id = if self.distinct_images { format!("image-{}", requests.len()) } else { "fixture".into() };
                    json!({"id":id,"status":"queued"})
                },
                ImageAction::Check(id) => {
                    // A null stage finishes the job of this check, and a text fails it.
                    let stage = self.stages.lock().unwrap().pop_front().unwrap_or_default();
                    if let Some(error) = stage.as_str() {
                        json!({"id":id,"status":"failed","error":error})
                    } else if let Some(progress) = Some(stage).filter(|stage| !stage.is_null()) {
                        json!({"id":id,"status":"running","progress":progress})
                    } else {
                        let request = self.submitted.lock().unwrap().last().cloned().unwrap_or_default();
                        let asset_id = if self.distinct_images { id } else { "asset" };
                        let loras = request["loras"].as_array().into_iter().flatten().map(|layer| {
                            // A real-scale file reports the checksum its catalog entry lists.
                            let sha = if self.real_scale {
                                layer["path"].as_str().unwrap_or_default().trim_end_matches(".safetensors")
                            } else { "fixture-adapter" };
                            json!({"name":layer["path"], "scale":layer["scale"], "sha256":sha})
                        }).collect::<Vec<_>>();
                        let (width, height) = if self.real_scale { fixture_pixels(&request) } else { (2, 3) };
                        let issues = if request["negative_prompt"] == "雪, 山" {
                            json!([{"pointer":"/negative_prompt","severity":"warning","kept_byte_len":3}])
                        } else { json!([]) };
                        let (steps, sampler) = if self.precision { fixture_sampling(&request) } else {
                            (request["steps"].clone(), request["sampler"].clone())
                        };
                        let mut done = json!({"id":id,"status":"completed","asset_id":asset_id,
                            "result":{"elapsed_ms":320 + self.queued,"queued_ms":self.queued,
                                "seed":request["seed"],"weights_digest":"fixture-weights","loras":loras,"issues":issues,
                                "effective":{"model":request["model"],"width":width,"height":height,
                                    "steps":steps,"cfg":if self.real_scale { request["cfg"].as_f64().map_or(Value::Null, |cfg| json!(cfg)) } else { request["cfg"].clone() },"sampler":sampler}}});
                        if self.precision && request["model"] == "moss-image" {
                            done["result"]["effective"]["precision"] = json!(request["precision"].as_str().unwrap_or("auto"));
                        }
                        done
                    }
                }
                ImageAction::Cancel(id) => {
                    self.cancels.lock().unwrap().push(self.submitted.lock().unwrap().len());
                    let failed = self.lost_cancels.try_update(Ordering::Relaxed, Ordering::Relaxed, |left| left.checked_sub(1));
                    if failed.is_ok_and(|left| left % 2 == 0) { return Err(BackendError::Retry); }
                    json!({"id":if failed.is_ok() { "other" } else { id },"status":"cancelled"})
                }
            };
            Ok(serde_json::from_value(value).unwrap())
        })
    }

    fn asset<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<BackendImage, BackendError>> {
        Box::pin(async move {
            let mut bytes = b"GIF89a\x02\x00\x03\x00".to_vec();
            if self.distinct_images { bytes.extend_from_slice(id.as_bytes()); }
            Ok(BackendImage { mime: "image/gif".into(), bytes })
        })
    }
}

impl Model for Scripted {
    fn family(&self) -> &str { "fixture" }

    fn image_backend(&self) -> Option<Box<dyn ImageBackend + '_>> { (!self.offline).then(|| Box::new(self) as _) }

    fn complete<'a>(&'a self, req: ModelRequest, _: &'a (dyn Fn(Delta) + Send + Sync))
        -> BoxFuture<'a, Result<ModelTurn, ModelError>>
    {
        Box::pin(async move {
            self.model_calls.fetch_add(1, Ordering::Relaxed);
            self.offered.lock().unwrap().clone_from(&req.tools.iter().map(|tool| tool.name.clone()).collect());
            let mut turn = ModelTurn { text: "done".into(), ..Default::default() };
            if let Some(Message::User { text, .. }) = req.messages.last()
                && let Ok(mut args) = serde_json::from_str::<Value>(text)
            {
                let name = if let Some(tool) = args.get("studio_fixture_tool").and_then(Value::as_str).map(str::to_owned) {
                    args.as_object_mut().unwrap().remove("studio_fixture_tool");
                    tool
                } else if args.get("studio_fixture_edit") == Some(&Value::Bool(true)) {
                    args.as_object_mut().unwrap().remove("studio_fixture_edit");
                    "studio.save".into()
                } else if args["generate"] == true { "generate".into() } else { "ha_call_service".into() };
                turn.tool_calls.push(ToolCallReq {
                    call_id: "fixture-call".into(), name, args, thought: None,
                });
            }
            Ok(turn)
        })
    }
}

async fn route<S>(mut app: S, request: Request<Body>) -> axum::response::Response
where
    S: ServiceExt<Request<Body>, Response = axum::response::Response, Error = std::convert::Infallible>,
{
    app.call(request).await.unwrap()
}

struct Fixture {
    _dir: tempfile::TempDir,
    data: PathBuf,
    addr: SessionAddr,
    kernel: SessionKernel,
    http: axum::Router,
}

impl Fixture {
    async fn new(model: Scripted) -> Self {
        Self::with_full_team(model, false).await
    }

    async fn with_full_team(model: Scripted, full_team: bool) -> Self {
        Self::with_manifest(model, full_team, MANIFEST).await
    }

    async fn with_manifest(model: Scripted, full_team: bool, manifest: &str) -> Self {
        Self::with_service(model, full_team, manifest, SERVICE).await
    }

    async fn with_service(model: Scripted, full_team: bool, manifest: &str, service: &str) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(workspace.join(".vf")).unwrap();
        std::fs::write(workspace.join(".vf/plugin.toml"), manifest).unwrap();
        support::write_executable(&workspace.join(".vf/worker"), service, 0o700);
        let data = dir.path().join("data");
        std::fs::create_dir(&data).unwrap();
        let trust = TrustStore::json_file(data.join("plugin-trust.json")).unwrap();
        let preview = PluginPreview::read(&workspace, Path::new(".vf")).unwrap();
        trust.grant(&workspace, ID, &preview.content_hash).unwrap();
        let config = KernelConfig {
            data_dir: data.clone(), model: Arc::new(model), streams: None, log_poll: None,
            registry: Arc::new(Registry::new(builtin::core_contributions(PermissionMode::FullAccess))),
        };
        let kernel = if full_team {
            SessionKernel::start_with_plugin_host(config, Arc::new(PluginHost::new(
                Arc::new(trust), vf_harness_proto::ext::SandboxPolicy::danger_full_access(),
            )))
        } else {
            SessionKernel::start_with_permission_mode(config, Some(PermissionMode::FullAccess))
        }.unwrap();
        let addr = kernel.open(workspace, HostInjection::default()).await.unwrap();
        let http = vf_harness::front::web::router(kernel.clone());
        Self { _dir: dir, data, addr, kernel, http }
    }

    async fn request(&self, method: &str, suffix: &str, value: Value) -> (StatusCode, Value) {
        let response = route(self.http.clone(), Request::builder().method(method)
            .uri(format!("/v1/sessions/{}/plugins/{ID}/{suffix}", self.addr.session))
            .header("content-type", "application/json").body(Body::from(value.to_string())).unwrap())
            .await;
        let status = response.status();
        if method == "GET" && status.is_success() { assert_eq!(response.headers()["cache-control"], "no-store"); }
        let body = to_bytes(response.into_body(), 512 * 1024).await.unwrap();
        (status, serde_json::from_slice(&body).unwrap())
    }

    async fn ui(&self, tool: &str, op: &str, args: Value, confirmed: bool) -> (StatusCode, Value) {
        self.request("POST", "ui-call", json!({"tool":tool,"op_id":op,"args":args,"confirmed":confirmed})).await
    }

    async fn prompt(&self, op: String, args: &Value) {
        self.kernel.dispatch(KernelCommand::Prompt {
            addr: self.addr.clone(), op: OpId(op), content: vec![ContentPart::Text { text: args.to_string() }],
            expected_head: None, turn_key: None, plan_implement: false,
        }).await.unwrap();
    }

    fn count(&self, file: &str, sql: &str) -> i64 {
        rusqlite::Connection::open(self.data.join(file)).unwrap().query_row(sql, [], |row| row.get(0)).unwrap()
    }
}

#[tokio::test]
async fn media_views_round_trip_through_plugin_registration_and_reads() {
    let mut rows: Vec<_> = [("a1",2880,1800),("b2",1080,1920),("c3",1600,1600),("d4",3840,1080),("e5",1280,720)]
        .into_iter().cycle().take(22).enumerate().map(|(index, (hash, width, height))| json!({
            "id":format!("image-{index}"), "hash":hash.repeat(32), "width":width, "height":height,
            "label":format!("Study {}", index + 1), "group":if index < 2 {"Contact sheet A"} else {"Contact sheet B"},
            "starred":index % 4 == 0,
        })).collect();
    rows.insert(2, json!({"id":"pending","pending":true,"group":"Contact sheet A","task_id":"job","slot_id":"slot","progress_text":"12/28"}));
    let response = json!({"content":json!({"items":rows,"total":rows.len()}).to_string()});
    let service = SERVICE.replace("    esac\ndone", &format!(r#"        *'"name":"media_rows"'*) reply "$id" '{response}' ;;
    esac
done"#));
    let fixture = Fixture::with_service(Scripted::default(), false,
        include_str!("../../../web/fixtures/plugins/media.toml"), &service).await;
    let workspace = fixture.kernel.session_workspace(&fixture.addr.session).unwrap();
    fixture.kernel.plugin_documents(ID, Some(&workspace)).unwrap().put("media", "sheet", None, json!({
        "single": [rows[0]], "images": [rows[0],rows[4]],
        "boxes": [
            {"id":"safe","x":0.10,"y":0.12,"w":0.32,"h":0.48,"label":"Selected region","selected":true},
            {"id":"overscan","x":0.51,"y":0.34,"w":0.39,"h":0.50,"label":"Outside guide","tone":"warning"}
        ],
        "layers": [
            {"id":"grain","title":"Paper grain texture","origin":"from Matte preset","on":true,"strength":0.7,"modified":true,
                "marks":[{"value":0.8,"label":"Suggested 0.80","emphasis":true}]},
            {"id":"gloss","title":"Spot gloss","origin":"shared","on":false,"strength":0.35},
        ],
        "layer_summary": [{"text":"2 layers"}, {"text":"Paper grain 0.70","modified":true}],
        "finish": ["matte"],
        "finishes": (["matte","deckle edge","warm white","archival","cotton rag","embossed"]
            .map(|name| json!({"value":name,"label":name}))),
    })).unwrap();
    let (status, query) = fixture.ui("media_rows", "read-sheets", json!({"limit":50}), false).await;
    assert_eq!(status, StatusCode::OK);
    let decoded: Value = serde_json::from_str(query["content"].as_str().unwrap()).unwrap();
    assert_eq!(decoded["items"], json!(rows));
    let (status, view_state) = fixture.request("GET", "view-state", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let mut plugins = fixture.kernel.snapshot(&fixture.addr).unwrap().plugins;
    assert_eq!(plugins.len(), 1);
    let mut plugin = plugins.remove(0);
    plugin.as_object_mut().unwrap().remove("plugin_path");
    plugin.as_object_mut().unwrap().remove("manifest_path");
    assert_eq!(plugin["views"].as_array().unwrap().len(), 8);
    fixture.kernel.shutdown().await;
    if let Some(dir) = std::env::var_os("VF_PLUGIN_FIXTURE_DIR") {
        std::fs::write(PathBuf::from(dir).join("media.json"),
            serde_json::to_vec(&json!({"plugin":plugin,"view_state":view_state,"query":query})).unwrap()).unwrap();
    }
}

#[tokio::test]
async fn workbench_snapshot_and_direct_run_share_the_manifest() {
    let model = Scripted::default();
    let model_calls = model.model_calls.clone();
    let fixture = Fixture::with_manifest(model, false,
        include_str!("../../../web/fixtures/plugins/workbench.toml")).await;
    let workspace = fixture.kernel.session_workspace(&fixture.addr.session).unwrap();
    let sources: Vec<_> = ["Studio mix", "Broadcast", "Field recorder", "Guest microphone", "Interview mix",
        "Music bed", "Room recording", "Telephone", "Web stream"].into_iter().enumerate()
        .map(|(i, label)| json!({"value": if i == 0 { "studio".into() } else { i.to_string() },
            "label": label, "badge": match i { 0 => Some("default"), 1 => Some("shared"), _ => None }}))
        .collect();
    fixture.kernel.plugin_documents(ID, Some(&workspace)).unwrap().put("review", "setup", None, json!({
        "sources": sources,
        "rows": [
            {"id":"speech","kind":"caption","label":"Speech","value":"Interview tracks","badge":"pinned","depth":0},
            {"id":"room","kind":"caption","label":"Room tone","value":"Ambience","depth":1},
            {"id":"mode","kind":"mode","label":"Mix","value":"stereo","depth":1},
            {"id":"source","kind":"caption","label":"Recording","value":"Stereo","depth":2},
            {"id":"channels","kind":"field","label":"Channels","value":["l"],"modified":true,"depth":2},
            {"id":"monitor","kind":"field","label":"Monitor","value":["l","r"],"modified":false,"depth":2},
            {"id":"preview","kind":"field","label":"Reference channel balance for the headphone preview","value":["r"],"depth":3,"notice":true},
            {"id":"missing","kind":"notice","depth":3}
        ]
    })).unwrap();
    let mut events = fixture.kernel.subscribe(&fixture.addr, Cursor::Live).unwrap();
    let mut view_state = loop {
        let (status, state) = fixture.request("GET", "view-state", Value::Null).await;
        assert_eq!(status, StatusCode::OK);
        if state["service_health"]["state"] == "running" { break state; }
        assert!(events.next().await.is_some(), "workbench service must start");
    };
    let mut plugins = fixture.kernel.snapshot(&fixture.addr).unwrap().plugins;
    assert_eq!(plugins.len(), 1);
    let registration = plugins[0].as_object_mut().unwrap();
    registration.remove("plugin_path");
    registration.remove("manifest_path");
    let footer = &registration["views"][0]["spec"]["footer"]["primary"]["action"];
    assert_eq!(footer["kind"], "run");
    fixture.kernel.dispatch(KernelCommand::RunPluginTool {
        addr: fixture.addr.clone(), op: OpId("workbench-run".into()), plugin: ID.into(),
        tool: footer["tool"].as_str().unwrap().into(),
        args: footer["args"].clone(), summary: footer["summary"].as_str().unwrap().into(),
    }).await.unwrap();
    loop {
        if let ServerEvent::RunState { phase, .. } = events.next().await.unwrap().ev {
            if phase == RunPhase::Done { break; }
            assert!(matches!(phase, RunPhase::Running | RunPhase::Parked), "{phase:?}");
        }
    }
    assert_eq!(model_calls.load(Ordering::Relaxed), 0);
    assert!(fixture.kernel.snapshot(&fixture.addr).unwrap().nodes.iter().any(|node|
        node.body.contains("Audio review completed")));
    fixture.kernel.shutdown().await;
    view_state.as_object_mut().unwrap().remove("live_state_seq");
    let rendered = format!("{}\n", serde_json::to_string_pretty(&json!({
        "plugin": plugins.remove(0), "view_state": view_state,
    })).unwrap());
    if let Some(dir) = std::env::var_os("VF_PLUGIN_FIXTURE_DIR") {
        std::fs::write(PathBuf::from(dir).join("workbench.json"), rendered).unwrap();
    } else {
        assert_eq!(rendered, include_str!("../../../web/fixtures/plugins/workbench.json"));
    }
}

#[test]
fn reference_manifests_use_spec_pages_and_host_gates() {
    use vf_harness::ext::manifest::Manifest;
    use vf_harness_proto::view::ViewKind;
    let studio = Manifest::parse(include_str!("../../../plugins/image-studio/plugin.toml")).unwrap_err();
    assert_eq!(studio.pointer, "/capabilities/docs/user");
    let home = Manifest::parse(include_str!("../../../plugins/home-assistant/plugin.toml")).unwrap();
    assert_eq!(home.views.len(), 3);
    assert!(home.views.iter().all(|view| view.kind == ViewKind::Spec && view.entrypoint.is_none()));
    assert_eq!(home.capabilities.tools[0].confirm_domains(), ["lock"]);
}

#[tokio::test(start_paused = true)]
async fn page_state_excludes_user_docs_and_receipt_cursor_covers_the_last_page() {
    let manifest = format!("{}{}", MANIFEST.replace("state = true", "state = true\nslots = [\"page\"]"), r#"
[[view]]
id = "recipes"
title = "Recipes"
data = { recipes = "docs.workspace.recipes" }
[view.spec]
sections = [{ kind = "section", title = "Recipes" }]
"#);
    let fx = Fixture::with_manifest(Scripted::default(), false, &manifest).await;
    let workspace = fx.kernel.session_workspace(&fx.addr.session).unwrap();
    fx.kernel.plugin_documents(ID, Some(&workspace)).unwrap()
        .put("recipes", "portrait", None, json!({"guidance":6})).unwrap();
    fx.kernel.plugin_documents(ID, None).unwrap()
        .put("private", "sample", None, json!("private fixture")).unwrap();
    let (status, view) = fx.request("GET", "view-state", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(view["service_health"]["state"], "starting");
    assert_eq!(view["workspace_docs"]["recipes"]["portrait"]["value"]["guidance"], 6);
    assert!(!view.to_string().contains("private"));
    let (status, answer) = fx.ui("erase", "guard", json!({}), false).await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(answer["reason"], "this action cannot be undone");
    assert_eq!(fx.ui("costly", "guard", json!({}), true).await.0, StatusCode::UNPROCESSABLE_ENTITY);

    let conn = rusqlite::Connection::open(fx.data.join("harness.sqlite")).unwrap();
    conn.execute("WITH RECURSIVE ids(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM ids WHERE i<70)
        INSERT INTO node (session_id,kind,created_ms) SELECT session.id,'tool_call',42 FROM ids JOIN session ON uid=?1",
        [&fx.addr.session]).unwrap();
    conn.execute("INSERT INTO plugin_receipt_index (call_node_id,plugin_id,tool_name,session_id,branch_id,status,created_ms)
        SELECT n.id,?1,'generate',n.session_id,'main','succeeded',42 FROM node n JOIN session s ON s.id=n.session_id
        WHERE s.uid=?2 AND n.kind='tool_call'", [ID, &fx.addr.session]).unwrap();
    let (_, first) = fx.request("GET", "receipts?limit=64", Value::Null).await;
    let first = first.as_array().unwrap();
    assert_eq!(first.len(), 64);
    let last = first.last().unwrap()["call_node_id"].as_i64().unwrap();
    let (_, rest) = fx.request("GET", &format!("receipts?limit=64&before_ms=42&before_node_id={last}"), Value::Null).await;
    let rest = rest.as_array().unwrap();
    assert_eq!(rest.len(), 6);
    assert_eq!(rest[0]["call_node_id"], last - 1);
    fx.kernel.shutdown().await;
}

#[tokio::test(start_paused = true)]
async fn ui_call_exposes_undo_only_for_successful_writes_and_excludes_it_from_audit() {
    let fx = Fixture::new(Scripted::default()).await;
    for (i, (name, fail, status, offered)) in [
        ("generate", false, StatusCode::OK, true), ("generate", true, StatusCode::OK, false),
        ("inspect", false, StatusCode::OK, false), ("erase", false, StatusCode::OK, false),
        ("costly", false, StatusCode::UNPROCESSABLE_ENTITY, false),
    ].into_iter().enumerate() {
        let (got, body) = fx.ui(name, &format!("undo-{i}"), json!({"fixture_undo":true,"fail":fail}), true).await;
        assert_eq!(got, status);
        assert_eq!(body.get("undo").is_some(), offered, "{body}");
        if offered { assert_eq!(body["undo"]["args"], json!({"level":1})); }
    }
    assert_eq!(fx.count("plugin_store.sqlite", "SELECT count(*) FROM plugin_ui_audit WHERE op_id LIKE 'undo-%'"), 3);
    assert_eq!(fx.count("plugin_store.sqlite", "SELECT count(*) FROM plugin_ui_audit WHERE instr(summary_json, 'undo') > 0"), 0);
    fx.kernel.shutdown().await;
}

#[tokio::test(start_paused = true)]
async fn ui_call_returns_published_state_without_storing_it_in_audit() {
    let service = SERVICE.replace(r#""name":"publish""#, r#""name":"generate""#);
    let fx = Fixture::with_service(Scripted::default(), false, MANIFEST, &service).await;
    let (_, initial) = fx.request("GET", "view-state", Value::Null).await;
    assert_eq!(initial["live_state"], json!({}));
    let mut seq = initial["live_state_seq"].as_u64().unwrap();
    let args = json!({});
    for (op, value) in [("publish-first", 100), ("publish-second", 199)] {
        let (status, reply) = fx.ui("generate", op, args.clone(), false).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(reply["content"], "published");
        assert_eq!(reply["live_state"]["e1"], value);
        let published = reply["live_state_seq"].as_u64().unwrap();
        assert!(published > seq);
        seq = published;
        let (_, view) = fx.request("GET", "view-state", Value::Null).await;
        assert_eq!(view["live_state"], reply["live_state"]);
        assert_eq!(view["live_state_seq"], seq);
        assert_eq!(fx.ui("generate", op, args.clone(), false).await, (status, reply));
    }
    assert_eq!(fx.count("plugin_store.sqlite", "SELECT count(*) FROM plugin_ui_audit"), 2);
    assert_eq!(fx.count("plugin_store.sqlite", "SELECT count(*) FROM plugin_ui_audit
        WHERE json_type(summary_json, '$.live_state') IS NOT NULL OR json_type(summary_json, '$.live_state_seq') IS NOT NULL"), 0);
    fx.kernel.shutdown().await;
}

#[tokio::test(start_paused = true)]
async fn coalescer_20hz_ui_call_d1_guard_and_m4_actuate_gates() {
    let (clock, held) = std::sync::mpsc::channel::<()>();
    let clock_guard = tokio::task::spawn_blocking(move || held.recv());
    let model = Scripted::default();
    let offered = model.offered.clone();
    let fx = Fixture::new(model).await;
    assert_eq!(fx.request("GET", "view-state", Value::Null).await.0, StatusCode::OK);
    let seq = || fx.count("harness.sqlite", "SELECT max(seq) FROM change_log");
    let before = seq();
    assert_eq!(fx.ui("publish", "unused", json!({}), false).await.1["content"], "published");
    assert_eq!(seq(), before);
    assert_eq!(fx.request("GET", "view-state", Value::Null).await.1["live_state"]["e1"], 100);

    let mut events = fx.kernel.subscribe(&fx.addr, Cursor::Live).unwrap();
    let started = tokio::time::Instant::now();
    let (status, published) = fx.ui("publish", "unused", json!({}), false).await;
    assert_eq!(status, StatusCode::OK);
    assert!(started.elapsed() <= Duration::from_millis(10));
    tokio::time::advance(Duration::from_millis(50)).await;
    let mut observed = 0;
    loop {
        let event = events.next().await.unwrap();
        if let ServerEvent::PluginViewPatch(patch) = event.ev {
            observed += 1;
            assert!(observed <= 2);
            assert_eq!(event.seq, None);
            if !patch.live_state.is_empty() {
                assert_eq!(json!(patch.live_state), json!({"e0":198,"e1":199,"e2":200}));
                assert_eq!(patch.live_state_seq, published["live_state_seq"].as_u64());
                break;
            }
        }
    }
    assert_eq!(seq(), before);
    let (status, reply) = fx.ui("generate", "needs-run", json!({}), false).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(reply, json!({"code":"backend_task_requires_run","message":"long-running backend tasks must run through a session turn"}));
    assert_eq!(fx.count("harness.sqlite", "SELECT count(*) FROM backend_task"), 0);

    let cases = [
        json!({"entity_id":"lock.front","extra":"x".repeat(2048)}),
        json!({"entity_id":["light.hall","lock.front"]}),
        json!({"target":{"entity_id":["lock.back"]}}),
        json!({"domain":"light","entity_id":"lock.front"}),
        json!({}),
    ];
    for (i, args) in cases.iter().enumerate() {
        let (status, body) = fx.ui("ha_call_service", &format!("actuate-{i}"), args.clone(), false).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(body["code"], "confirm_required");
        let reason = if i < 3 { "lock always asks" } else { "target domain could not be verified, always asks" };
        assert_eq!(body["reason"], reason);
    }
    assert_eq!(fx.ui("inspect", "unused", json!({}), false).await.1["content"], "0");

    for (i, args) in cases.iter().enumerate() {
        let op = format!("actuate-{i}");
        let first = fx.ui("ha_call_service", &op, args.clone(), true).await;
        assert_eq!(first.0, StatusCode::OK);
        assert_eq!(first.1["content"], (i + 1).to_string());
        assert_eq!(fx.ui("ha_call_service", &op, args.clone(), true).await, first);
        fx.prompt(format!("agent-{i}"), args).await;
        loop {
            let event = events.next().await.unwrap();
            assert!(!matches!(event.ev, ServerEvent::RunState { phase: RunPhase::Done, .. }), "no device approval for {args}");
            if let ServerEvent::ApprovalRequested { approval, reason, args: got, session_rule, .. } = event.ev {
                assert_eq!(&got, args);
                assert!(session_rule.is_none());
                let expected = if i < 3 { "lock always asks" } else { "target domain could not be verified, always asks" };
                assert_eq!(reason.as_deref(), Some(expected));
                assert_eq!(event_reason(&fx.kernel, &fx.addr, approval.call_node_id), reason);
                fx.kernel.dispatch(KernelCommand::Resolve { approval, decision: ApprovalDecision::Deny }).await.unwrap();
                break;
            }
        }
        next_done(&mut events).await;
    }
    assert_eq!(fx.count("plugin_store.sqlite", "SELECT count(*) FROM plugin_ui_audit WHERE tool_name='ha_call_service'"), 5);
    fx.kernel.set_permission_mode(&fx.addr.session, PermissionMode::SandboxAuto).unwrap();
    fx.prompt("ordinary".into(), &json!({"entity_id":"light.office"})).await;
    loop {
        let ev = events.next().await.unwrap().ev;
        assert!(!matches!(ev, ServerEvent::RunState { phase: RunPhase::Done, .. }), "no ordinary device approval");
        if let ServerEvent::ApprovalRequested { approval, reason, session_rule, .. } = ev {
            assert!(reason.is_none());
            let rule = session_rule.unwrap();
            assert_eq!(rule.id, "actuate:fixture.panel:ha_call_service:light");
            assert_eq!(rule.label, "Allow ha_call_service on light.* in this session");
            fx.kernel.dispatch(KernelCommand::Resolve { approval, decision: ApprovalDecision::AllowSession }).await.unwrap();
            break;
        }
    }
    next_done(&mut events).await;
    assert_eq!(fx.ui("inspect", "unused", json!({}), false).await.1["content"], "6");
    assert_team_device_denied(&fx, &offered, vf_harness_proto::events::TeamPreset::WorkspaceWrite).await;
    let session = fx.kernel.list_sessions(&Default::default()).unwrap().sessions.into_iter()
        .find(|session| session.uid == fx.addr.session).unwrap();
    fx.kernel.update_session(&fx.addr.session, vf_harness::kernel::sessions::SessionUpdate {
        expected_meta_rev: session.meta_rev, archived: Some(true), title: None, force: false, cwd: None,
    }).unwrap();
    assert_eq!(fx.ui("generate", "archived", json!({}), false).await.1["code"], "session_archived");
    assert_eq!(fx.request("GET", "view-state", Value::Null).await.0, StatusCode::OK);
    fx.kernel.shutdown().await;
    drop(clock);
    assert!(clock_guard.await.unwrap().is_err());
}

#[tokio::test(start_paused = true)]
async fn full_team_hides_device_tools_and_refuses_direct_calls() {
    let model = Scripted::default();
    let offered = model.offered.clone();
    let fx = Fixture::with_full_team(model, true).await;
    assert_team_device_denied(&fx, &offered, vf_harness_proto::events::TeamPreset::Full).await;
    fx.kernel.shutdown().await;
}

async fn assert_team_device_denied(fx: &Fixture, offered: &Mutex<Vec<String>>, preset: vf_harness_proto::events::TeamPreset) {
    let team = fx.kernel.dispatch(KernelCommand::CreateTeam {
        op: OpId("device-team".into()), workspace: fx.kernel.session_workspace(&fx.addr.session).unwrap().display().to_string(),
        preset, brief: json!({"entity_id":"light.office"}).to_string(), selection: None, session_uid: None,
        attachments: Vec::new(),
    }).await.unwrap().result.unwrap();
    let team_addr = SessionAddr { session: team["lead"].as_str().unwrap().into(), branch: "main".into() };
    next_done(&mut fx.kernel.subscribe(&team_addr, Cursor::After(0)).unwrap()).await;
    let offered = offered.lock().unwrap();
    assert!(offered.iter().any(|name| name == "inspect"));
    assert!(!offered.iter().any(|name| name == "ha_call_service"));
    assert!(fx.kernel.snapshot(&team_addr).unwrap().nodes.iter().any(|node|
        node.body.contains("Denied by policy (a team run cannot control devices)")));
}

fn event_reason(kernel: &SessionKernel, addr: &SessionAddr, call: i64) -> Option<String> {
    kernel.snapshot(addr).unwrap().approvals.into_iter().find(|view| view.approval.call_node_id == call).unwrap().reason
}

async fn next_done(events: &mut vf_harness::kernel::EventStream) {
    loop {
        match events.next().await.unwrap().ev {
            ServerEvent::RunState { phase: RunPhase::Done, .. } => return,
            ServerEvent::RunState { phase: RunPhase::Failed | RunPhase::Aborted | RunPhase::Interrupted | RunPhase::Fenced, .. } =>
                panic!("run ended before completing"),
            ServerEvent::Error { code, message, .. } => panic!("{code}: {message}"),
            _ => {}
        }
    }
}

#[tokio::test(start_paused = true)]
async fn m5_waiting_job_stages_and_generation_only_receipt_ms() {
    let cases = [
        ("queued", Some(3)), ("queued", Some(1)), ("loading_model", None),
        ("encoding_prompt", None), ("denoising", None), ("decoding_vae", None),
        ("upscaling", None), ("future_stage", None),
    ];
    let manifest = format!("{}{}", MANIFEST.replace("state = true", "state = true\nslots = [\"page\"]"), r#"
[[view]]
id = "work"
title = "Current work"
data = { progress = "tasks" }
[view.spec]
sections = [{ kind = "section", title = "Current work" }]
"#);
    for queued in [1200, 200, 0] {
        let (clock, held) = std::sync::mpsc::channel::<()>();
        let clock_guard = tokio::task::spawn_blocking(move || held.recv());
        let fx = Fixture::with_manifest(Scripted { queued, stages: Mutex::new(cases.iter().map(|(stage, pos)|
            json!({"stage":stage,"queue_position":pos,"step":if *stage == "denoising" { 12 } else { 50 },"total_steps":50})
        ).collect()), ..Scripted::default() }, false, &manifest).await;
        let mut events = fx.kernel.subscribe(&fx.addr, Cursor::Live).unwrap();
        let mut patches = fx.kernel.subscribe(&fx.addr, Cursor::Live).unwrap();
        let db = rusqlite::Connection::open(fx.data.join("harness.sqlite")).unwrap();
        let version = || db.query_row("PRAGMA data_version", [], |row| row.get::<_, i64>(0)).unwrap();
        let mut during_task = None;
        assert_eq!(fx.kernel.plugin_view_state(&fx.addr.session, ID).await.unwrap()["active_tasks"], json!([]));
        fx.prompt("image".into(), &json!({"generate":true})).await;
        for (stage, pos) in cases {
            loop {
                let ev = events.next().await.unwrap().ev;
                assert!(!matches!(ev, ServerEvent::RunState { phase: RunPhase::Done, .. }), "missing stage {stage}");
                if let ServerEvent::RunProgress { stage: RunProgressStage::WaitingJob {
                    backend_stage: Some(actual), queue_position, ..
                }, completed, total, detail, .. } = ev {
                    assert_eq!(actual, stage);
                    assert_eq!(queue_position, pos);
                    assert_eq!(completed, Some(if stage == "denoising" { 12 } else { 50 }));
                    assert_eq!(total, Some(50));
                    assert!(detail.is_none());
                    assert_eq!(*during_task.get_or_insert_with(version), version(), "progress wrote to SQLite");
                    let state = fx.kernel.plugin_view_state(&fx.addr.session, ID).await.unwrap();
                    let task = &state["active_tasks"][0];
                    assert!(task["call_node_id"].as_i64().unwrap() > 0);
                    assert!(task["started_ms"].as_i64().unwrap() > 0);
                    assert_eq!(task["stage"], stage);
                    assert_eq!(task["session_uid"], fx.addr.session);
                    assert_eq!(task["item_index"], 1);
                    assert_eq!(task["item_count"], 1);
                    assert_eq!(task["completed"], json!(completed));
                    assert_eq!(task["total"], json!(total));
                    assert_eq!(task["queue_position"], json!(pos));
                    tokio::time::advance(Duration::from_millis(50)).await;
                    loop {
                        if let ServerEvent::PluginViewPatch(patch) = patches.next().await.unwrap().ev
                            && let Some(tasks) = patch.active_tasks
                            && tasks.first().is_some_and(|task| task.stage.as_deref() == Some(stage)
                                && task.queue_position.map(u64::from) == pos)
                        {
                            assert_eq!(patch.plugin_id, ID);
                            assert_eq!(json!(tasks), state["active_tasks"]);
                            break;
                        }
                    }
                    tokio::time::advance(Duration::from_millis(200)).await;
                    break;
                }
            }
        }
        next_done(&mut events).await;
        assert_eq!(fx.kernel.plugin_view_state(&fx.addr.session, ID).await.unwrap()["active_tasks"], json!([]));
        tokio::time::advance(Duration::from_millis(50)).await;
        loop {
            if let ServerEvent::PluginViewPatch(patch) = patches.next().await.unwrap().ev
                && patch.active_tasks == Some(vec![])
            {
                assert_eq!(patch.plugin_id, ID);
                break;
            }
        }
        let result = fx.kernel.snapshot(&fx.addr).unwrap().nodes.into_iter()
            .find(|node| node.body.starts_with("Image generated.")).unwrap().body;
        let want = if queued > 1000 { "320 ms, queued 1200 ms" } else { "320 ms" };
        assert!(result.contains(want), "{result}");
        assert_eq!(result.contains(", queued "), queued > 1000);
        fx.kernel.shutdown().await;
        drop(clock);
        assert!(clock_guard.await.unwrap().is_err());
    }
}

const STUDIO: &str = "image-studio";
const HOME: &str = "home-assistant";

async fn studio_call(kernel: &SessionKernel, serial: &mut u32, tool: &str, args: Value) -> Value {
    *serial += 1;
    let reply = kernel.global_plugin_ui_call(STUDIO.into(), vf_harness::kernel::plugin_views::UiCall {
        tool: format!("studio.{tool}"),
        op_id: format!("studio-{}", serial),
        args,
        confirmed: true,
    }).await.unwrap();
    assert_eq!(reply["is_error"], false, "{tool}: {reply}");
    reply
}

async fn studio_query(kernel: &SessionKernel, serial: &mut u32, args: Value) -> Value {
    let reply = studio_call(kernel, serial, "query", args).await;
    serde_json::from_str(reply["content"].as_str().unwrap()).unwrap()
}

fn fixture_query(mut reply: Value) -> Value {
    reply.as_object_mut().unwrap().remove("rev");
    if let Some(cursor) = reply["next_cursor"].as_str() {
        let mut cursor: Value = serde_json::from_str(cursor).unwrap();
        if let Some(revision) = cursor.get_mut("r") { *revision = json!("fixture"); }
        reply["next_cursor"] = json!(cursor.to_string());
    }
    reply
}

async fn reference_view(
    kernel: &SessionKernel,
    addr: &SessionAddr,
    plugin: &str,
    snapshot: impl AsyncFn() -> Result<Value, KernelError>,
    ready: impl Fn(&Value) -> bool,
) -> Value
{
    // Subscribe before the first snapshot. Keep this stream separate from the run stream,
    // whose bounded queue may fill while a series of UI calls is in progress.
    let mut events = kernel.subscribe(addr, Cursor::Live).unwrap();
    loop {
        let state = snapshot().await.unwrap();
        if ready(&state) { return state; }
        let health = &state["service_health"];
        assert!(matches!(health["state"].as_str(), Some("starting" | "running")),
            "{plugin} stopped publishing its view: {health}");
        loop {
            let event = events.next().await.expect("reference plugin view stream closed");
            if matches!(event.ev, ServerEvent::PluginViewPatch(ref patch) if patch.plugin_id == plugin) {
                break;
            }
        }
    }
}

async fn studio_view(kernel: &SessionKernel, addr: &SessionAddr, ready: impl Fn(&Value) -> bool) -> Value {
    reference_view(kernel, addr, STUDIO, async || kernel.global_plugin_view_state(STUDIO).await, ready).await
}

#[derive(Default)]
struct ExprParseCache {
    exprs: std::collections::HashMap<String, vf_harness_proto::expr::Expr>,
    templates: std::collections::HashMap<String, Vec<vf_harness_proto::expr::TemplateSegment>>,
}

fn assert_reference_bindings(
    view: &Value,
    data: &Value,
    param: Option<&str>,
    local: &Value,
    split: Option<bool>,
    cache: &mut ExprParseCache,
) {
    use vf_harness_proto::expr::{EvalBudget, EvalContext, TemplateSegment, eval_parsed, parse_expr, parse_template};

    fn eval(expression: &str, ctx: &EvalContext<'_>, path: &str, cache: &mut ExprParseCache) -> Value {
        let budget = EvalBudget::default();
        let parsed = cache.exprs.entry(expression.to_owned()).or_insert_with(|| {
            parse_expr(expression, &budget)
                .unwrap_or_else(|error| panic!("{path}: {expression}: {error}"))
        });
        eval_parsed(parsed, ctx, &budget)
            .unwrap_or_else(|error| panic!("{path}: {expression}: {error}"))
    }

    fn check(node: &Value, ctx: &EvalContext<'_>, path: &str, cache: &mut ExprParseCache) {
        match node {
            Value::Object(fields) => {
                let kind = node["kind"].as_str().unwrap_or("");
                if let Some(when) = node["when"].as_str() {
                    let visible = eval(when, ctx, path, cache);
                    if visible == Value::Null || visible == false { return; }
                }
                let list = kind == "list";
                for (key, value) in fields {
                    if key == "when" || (list && matches!(key.as_str(), "key" | "group_by" | "group_meta" | "template" | "templates")) {
                        continue;
                    }
                    let field_path = format!("{path}/{key}");
                    let expr = matches!(key.as_str(), "args" | "source" | "options_source" | "indent" | "modified" | "progress" | "selected" | "disabled")
                        || kind == "viewer" && matches!(key.as_str(), "hashes" | "labels" | "index")
                        || key == "value" && matches!(kind, "choice" | "toggle" | "input" | "number" | "set_local" | "text");
                    if let Some(text) = value.as_str().filter(|_| expr) {
                        eval(text, ctx, &field_path, cache);
                    } else {
                        check(value, ctx, &field_path, cache);
                    }
                }
                if list {
                    let source = node["source"].as_str().map_or(Value::Null, |source| eval(source, ctx, path, cache));
                    assert!(source.is_null() || source.is_array(), "{path}: list source is not an array");
                    for item in source.as_array().into_iter().flatten() {
                        let row = EvalContext { item: Some(item), ..*ctx };
                        for key in ["key", "group_by", "group_meta"] {
                            if let Some(expr) = node[key].as_str() { eval(expr, &row, path, cache); }
                        }
                        check(&node["template"], &row, &format!("{path}/template"), cache);
                        check(&node["templates"], &row, &format!("{path}/templates"), cache);
                    }
                }
            }
            Value::Array(items) => {
                for (index, value) in items.iter().enumerate() {
                    check(value, ctx, &format!("{path}/{index}"), cache);
                }
            }
            Value::String(text) if text.contains('{') => {
                let budget = EvalBudget::default();
                let parts = cache.templates.entry(text.clone()).or_insert_with(|| {
                    let source = text.replace("${", "{").replace('{', "${");
                    parse_template(&source, &budget)
                        .unwrap_or_else(|error| panic!("{path}: {text}: {error}"))
                });
                for part in parts.iter() {
                    if let TemplateSegment::Expr(expression) = part {
                        eval_parsed(expression, ctx, &budget)
                            .unwrap_or_else(|error| panic!("{path}: {text}: {error}"));
                    }
                }
            }
            _ => {}
        }
    }

    let mut doc = json!({});
    for (alias, source) in view["data"].as_object().into_iter().flatten() {
        let source = source.as_str().unwrap();
        doc[alias] = match source.split_once('.') {
            Some(("state", key)) => data["live_state"][key].clone(),
            Some(("records", key)) => data["recent_records"][key].clone(),
            Some(("docs", key)) if key.starts_with("user.") => data["user_docs"][&key["user.".len()..]].clone(),
            Some(("docs", key)) if key.starts_with("workspace.") => data["workspace_docs"][&key["workspace.".len()..]].clone(),
            _ if source == "receipts.media" => data["recent_media_receipts"].clone(),
            _ if source == "receipts" => data["recent_receipts"].clone(),
            _ if source == "tasks" => data["active_tasks"].clone(),
            _ => panic!("unknown fixture data source {source}"),
        };
    }
    if let Some(param) = param { doc[view["param"].as_str().unwrap()] = json!(param); }
    if let Some(split) = split { doc["viewport"] = json!({"split":split}); }
    let ctx = EvalContext { doc: &doc, local, item: None };
    let page = view["id"].as_str().unwrap();
    check(&view["title"], &ctx, page, cache);
    check(&view["spec"], &ctx, page, cache);
}

fn assert_studio_bindings(views: &Value, state: &Value, local: &Value, image: &str, cache: &mut ExprParseCache) {
    let views = views.as_array().unwrap();
    assert_eq!(views.len(), 4);
    for view in views {
        let param = match view["id"].as_str().unwrap() {
            "image" => Some(image),
            "create" | "library" | "gallery" => None,
            id => panic!("missing bindings case for {id}"),
        };
        for split in [None, Some(false), Some(true)] {
            assert_reference_bindings(view, state, param, local, split, cache);
        }
    }
}

fn apply_reference_overlay(state: &Value, overlay: &Value) -> Value {
    let mut state = state.clone();
    for (key, patch) in overlay.as_object().unwrap() {
        if key == "live_state" {
            state[key].as_object_mut().unwrap().extend(patch.as_object().unwrap().clone());
        } else {
            state[key] = patch.clone();
        }
    }
    state
}

/// Checks that the one test a child process was asked to run did run and pass. A name that matches
/// no test also exits with success.
fn assert_child_passed(output: &std::process::Output) {
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success() && stdout.contains("1 passed"), "{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr));
}

#[tokio::test]
async fn reference_plugins_match_canonical_fixture_and_bindings() {
    const CHILD: &str = "VF_TEST_REFERENCE_PLUGIN_HOME";
    let Some(home) = std::env::var_os(CHILD).map(PathBuf::from) else {
        let dir = tempfile::tempdir().unwrap();
        let mut child = tokio::process::Command::new(std::env::current_exe().unwrap());
        child.args(["--exact", "reference_plugins_match_canonical_fixture_and_bindings", "--nocapture"])
            .env(CHILD, dir.path()).env("VESPERFORGE_HOME", dir.path())
            // Three kernels run in one unoptimized test future, which needs more than the default stack.
            .env("RUST_MIN_STACK", (16 << 20).to_string())
            .kill_on_drop(true);
        let output = tokio::time::timeout(Duration::from_secs(180), child.output()).await
            .expect("reference plugin fixture subprocess did not exit").unwrap();
        assert_child_passed(&output);
        return;
    };
    let root = home.join("workspace");
    let data = home.join("data");
    std::fs::create_dir_all(&data).unwrap();
    let trust = Arc::new(TrustStore::json_file(data.join("plugin-trust.json")).unwrap());
    let studio = home.join("plugins").join(STUDIO);
    std::fs::create_dir_all(&studio).unwrap();
    let clock = "Date.now = () => 4102444800000; Math.random = () => 0.25;\n";
    write_studio_plugin(&studio, clock);
    let ha_rel = PathBuf::from(".vf/plugins").join(HOME);
    let ha = root.join(&ha_rel);
    std::fs::create_dir_all(&ha).unwrap();
    std::fs::write(ha.join("plugin.toml"), include_str!("../../../plugins/home-assistant/plugin.toml")).unwrap();
    std::fs::write(ha.join("service.js"),
        format!("{clock}{}", include_str!("../../../plugins/home-assistant/service.js"))).unwrap();
    let preview = PluginPreview::read(&root, &ha_rel).unwrap();
    trust.grant(&root, HOME, &preview.content_hash).unwrap();
    let host = PluginHost::for_workspaces(trust).with_js_worker(env!("CARGO_BIN_EXE_vesperforge-harness"));
    let backend = Arc::new(Scripted { distinct_images: true, ..Scripted::default() });
    let kernel = SessionKernel::start_with_plugin_host(KernelConfig {
        data_dir: data.clone(), model: backend.clone(), streams: None, log_poll: None,
        registry: Arc::new(Registry::new(builtin::core_contributions(PermissionMode::FullAccess))),
    }, Arc::new(host)).unwrap();
    let addr = kernel.open(root, HostInjection::default()).await.unwrap();
    let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();
    let app = vf_harness::front::web::router(kernel.clone());
    let (_, settings) = host_request(&app, "GET", "/v1/settings", Value::Null).await;
    let global = settings["global_plugins"].as_array().unwrap().iter().find(|entry| entry["plugin_id"] == STUDIO).unwrap();
    assert!(global["diagnostic"].is_null(), "{global}");
    assert_eq!(global["manifest"]["views"].as_array().unwrap().iter().filter(|view| view["param"].is_null())
        .map(|view| view["id"].as_str().unwrap()).collect::<Vec<_>>(), ["create", "library", "gallery"]);
    let declarations = global["manifest"]["capabilities"]["tools"].as_array().unwrap();
    assert_eq!(declarations.len(), 9);
    assert!(declarations.iter().any(|tool| tool["name"] == "studio.look" && tool["class"] == "read"));
    assert!(declarations.iter().any(|tool| tool["name"] == "studio.query" && tool["class"] == "read" && tool["ui_only"] == true));
    assert!(declarations.iter().any(|tool| tool["name"] == "studio.workbench" && tool["ui_only"] == true));
    assert!(declarations.iter().any(|tool| tool["name"] == "studio.delete" && tool["confirm"] == true));
    assert!(!declarations.iter().any(|tool| tool["name"] == "studio.delete_images"));

    let gallery_empty = studio_view(&kernel, &addr, |state| {
        let live = &state["live_state"];
        live["workbench"]["recipe_name"] == "Untitled"
            && live["counts"].is_object()
            && live["changes"].as_array().is_some_and(Vec::is_empty)
    }).await;
    let untitled = &gallery_empty["live_state"]["workbench"];
    assert_eq!(untitled["summary"], "Enter a prompt or choose a slot with words");
    assert_eq!(untitled["primary_issue"]["pointer"], "/prompt");
    assert_eq!(untitled["ready"], false);
    let mut serial = 0;
    studio_call(&kernel, &mut serial, "save", json!({"target":"adapter","path":"film","adapter":{
        "file":"fixture.safetensors","label":"Portrait studies","default_scale":0.75,"default_sets":["film"],
        "prompt_sets":[
            {"id":"film","label":"Window light","positive":"soft film grain"},
            {"id":"mira","label":"Mira portrait","positive":"amber eyes","negative":"flat light"}
        ]
    }})).await;
    studio_call(&kernel, &mut serial, "save", json!({"target":"slot","path":"style","slot":{
        "label":"Style","default":["analogue"],"model_families":["full"],"items":[
            {"id":"analogue","label":"Analogue","positive":"warm colour grade",
             "loras":[{"file":"fixture.safetensors","use_sets":null}]},
            {"id":"studio","label":"Studio","positive":"studio lighting"}
        ]
    }})).await;
    let emblem = json!({"id":"emblem","label":"Emblem","default":["star"],"items":[
        {"id":"star","label":"Star","positive":"gold embroidery"}
    ]});
    let hat = json!({"id":"hat","label":"Hat","default":["beret"],"allow_none":false,"items":[
        {"id":"beret","label":"Beret","positive":"burgundy beret","slots":[emblem]},
        {"id":"none","label":"No hat","negative":"beret"}
    ]});
    let action = json!({"id":"action","label":"Action","default":["reading"],"items":[
        {"id":"reading","label":"Reading","positive":"holding a book"},
        {"id":"waiting","label":"Waiting","positive":"looking outside"}
    ]});
    let outfit = json!({"id":"outfit","label":"Outfit","default":["coat"],"allow_none":false,"items":[
        {"id":"coat","label":"Winter coat","positive":"wool coat",
         "loras":[{"file":"fixture.safetensors","scale":0.85,"use_sets":[]}],"slots":[hat,action]}
    ]});
    studio_call(&kernel, &mut serial, "save", json!({"target":"slot","path":"character","slot":{
        "label":"Character","default":["mira"],"allow_none":false,"items":[
            {"id":"mira","label":"Mira","positive":"silver hair","loras":[{"file":"fixture.safetensors","use_sets":["mira"]}],
             "slots":[outfit]},
            {"id":"pip","label":"Pip","positive":"orange ears"}
        ]
    }})).await;
    studio_call(&kernel, &mut serial, "save", json!({"target":"slot","path":"scene","slot":{
        "label":"Scene","default":["cafe"],"items":[
            {"id":"cafe","label":"Rainy café","positive":"window light"},
            {"id":"market","label":"Night market","positive":"paper lanterns"}
        ]
    }})).await;
    for (id, name, model, pinned) in [
        ("portraits", "Winter Portraits", "image-model", false),
        ("fixed", "Fixed Steps", "fixed-model", false),
        ("pinned", "Pinned Portrait", "image-model", true),
    ] {
        studio_call(&kernel, &mut serial, "save", json!({"target":"recipe","path":id,"recipe":{
            "name":name,"model":model,"prefix":{"positive":"editorial portrait"},
            "slots":[{"slot_id":"style"},{"slot_id":"character","pinned":pinned},
                 {"slot_id":"scene","after_prompt":true,"none_label":"Not added"}],
            "params":{"aspect":"3:4","seed":8208}
        }})).await;
    }
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"switch","value":"portraits"})).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"prompt","value":"Seated by a rain-streaked window"})).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"set_pick","path":"Scene","value":"market"})).await;
    let full = studio_view(&kernel, &addr, |state|
        state["live_state"]["workbench"]["recipe_id"] == "portraits" &&
        state["live_state"]["workbench"]["positive"].as_str().is_some_and(|text| text.contains("paper lanterns"))
    ).await;
    let workbench = &full["live_state"]["workbench"];
    assert!(workbench["rows"].as_array().unwrap().iter().any(|row| row["depth"] == 3));
    assert_eq!(workbench["ready"], true);
    let adapter_rows = workbench["adapter_rows"].as_array().unwrap();
    assert_eq!(adapter_rows.iter().map(|row| row["row_kind"].as_str().unwrap()).collect::<Vec<_>>(),
        ["controls", "words"]);
    assert_eq!(adapter_rows[0]["scale"], 0.85);
    assert_eq!(adapter_rows[1]["active_sets"], json!(["film","mira"]));

    let run = |op: &str, tool: &str, args: Value| KernelCommand::RunPluginTool {
        addr: addr.clone(), op: OpId(op.into()), plugin: STUDIO.into(), tool: format!("studio.{tool}"),
        summary: "Generate a studio image".into(), args,
    };
    {
        let mut stages = backend.stages.lock().unwrap();
        stages.extend([
            json!({"stage":"loading_weights"}),
            json!({"stage":"denoising","step":4,"total_steps":8}),
            json!({"stage":"upscaling"}),
        ]);
    }
    kernel.dispatch(run("studio-generate", "generate", json!({"base":"workbench"}))).await.unwrap();
    let mut progress = Vec::new();
    for (expected, copy) in [("loading_weights", "Loading weights"), ("denoising", "Step 4/8"), ("upscaling", "Upscaling")] {
        loop {
            let ev = events.next().await.unwrap().ev;
            assert!(!matches!(ev, ServerEvent::RunState { phase: RunPhase::Done, .. }), "missing {expected}");
            if matches!(ev, ServerEvent::RunProgress { stage: RunProgressStage::WaitingJob {
                backend_stage: Some(ref stage), ..
            }, .. } if stage == expected) { break; }
        }
        let active = kernel.global_plugin_view_state(STUDIO).await.unwrap()["active_tasks"].clone();
        assert_eq!(active[0]["stage"], expected);
        let create = &global["manifest"]["views"][0];
        let doc = json!({"tasks":active});
        let local = Value::Null;
        let ctx = vf_harness_proto::expr::EvalContext { doc: &doc, local: &local, item: None };
        let template = create["spec"]["footer"]["detail_items"][0]["text"].as_str().unwrap();
        let rendered = vf_harness_proto::expr::eval_template(
            &format!("${template}"), &ctx, &Default::default()).unwrap();
        assert_eq!(rendered, copy);
        progress.push(active);
    }
    next_done(&mut events).await;
    assert_eq!(backend.model_calls.load(Ordering::Relaxed), 0);
    assert!(backend.offered.lock().unwrap().is_empty());
    let generated = kernel.global_plugin_view_state(STUDIO).await.unwrap();
    let media = &generated["recent_media_receipts"][0];
    assert_eq!(media["attachments"][0]["meta"]["ordinal"], 1);
    assert_eq!(media["attachments"][0]["meta"]["provenance"]["group"], "Winter Portraits");
    assert_eq!(media["attachments"][0]["meta"]["provenance"]["group_meta"], json!(["", "seed 8208"]));
    let hash = media["attachments"][0]["blob_hash"].as_str().unwrap().to_owned();
    assert!(kernel.snapshot(&addr).unwrap().nodes.iter().any(|node| node.body.starts_with("Winter Portraits\n  Style · Analogue · default")
        && node.body.contains("\n  Character · Mira · default")));
    studio_call(&kernel, &mut serial, "save", json!({"target":"keep","images":["#1"],"keep":true})).await;
    let kept = kernel.global_plugin_view_state(STUDIO).await.unwrap();
    assert_eq!(kept["recent_media_receipts"][0]["attachments"][0]["pinned"], true);
    assert!(!kept["recent_records"]["changes"].as_array().unwrap().iter().any(|row| row["payload"]["path"] == "#1"));
    let preview = studio_call(&kernel, &mut serial, "read", json!({"section":"delete_preview","path":"Scene / Night market"})).await;
    assert!(preview["content"].as_str().unwrap().contains("1 historical images"));

    studio_call(&kernel, &mut serial, "save", json!({"target":"item","path":"outfit=coat","item":{"positive":"coarse wool coat"}})).await;
    studio_call(&kernel, &mut serial, "delete", json!({"target":"item","path":"scene=market"})).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"use_settings","image":"#1"})).await;
    let restored = studio_view(&kernel, &addr, |state|
        state["live_state"]["workbench"]["draft"]["locked_from_image"] == "#1"
    ).await;
    assert!(restored["live_state"]["workbench"]["rows"].as_array().unwrap().iter()
        .any(|row| row["note"]["action"]["op"] == "dismiss_orphan" || row["row_kind"] == "orphan_field"));
    let modified: Vec<_> = restored["live_state"]["workbench"]["rows"].as_array().unwrap().iter()
        .filter(|row| row["modified"] == true && row["row_kind"] != "orphan_field").map(|row| row["label"].clone()).collect();
    assert_eq!(modified, [json!("Scene")]);
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"open","value":{"target":"image","path":hash}})).await;
    let image = kernel.global_plugin_view_state(STUDIO).await.unwrap();
    assert!(image["live_state"]["image"]["rows"].as_array().unwrap().iter()
        .any(|row| row["note"].as_str().is_some_and(|note| note.contains("deleted since"))));
    kernel.dispatch(run("studio-replay","generate",json!({"replay_of":"#1"}))).await.unwrap();
    next_done(&mut events).await;
    assert_eq!(backend.submitted.lock().unwrap()[1]["seed"], 8208);
    kernel.dispatch(run("studio-upscale","upscale",json!({"image":"#1","scale":2}))).await.unwrap();
    next_done(&mut events).await;
    assert!(backend.submitted.lock().unwrap()[2]["input"].as_str().unwrap().starts_with("data:image/gif;base64,"));

    studio_call(&kernel, &mut serial, "workbench", json!({"op":"switch","value":"fixed"})).await;
    let fixed = studio_view(&kernel, &addr, |state|
        state["live_state"]["workbench"]["fixed_message"] == "Fixed at 8 steps"
    ).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"switch","value":"pinned"})).await;
    let pinned = studio_view(&kernel, &addr, |state|
        state["live_state"]["workbench"]["recipe_id"] == "pinned"
    ).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"set_param","field":"steps","value":99})).await;
    let blocked = studio_view(&kernel, &addr, |state|
        state["live_state"]["workbench"]["primary_issue"]["pointer"] == "/steps"
    ).await;
    assert_eq!(blocked["live_state"]["workbench"]["summary"], "This model accepts at most 50 steps");
    assert!(blocked["live_state"]["workbench"]["primary_issue"]["message"].is_string());
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"reset_param","field":"steps"})).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"mode","value":"compare"})).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"vary_target","value":"Hat"})).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"vary_values","value":["beret","none"]})).await;
    studio_view(&kernel, &addr, |state|
        state["live_state"]["workbench"]["generate_label"] == "Generate 2" && state["live_state"]["workbench"]["ready"] == true
    ).await;
    kernel.dispatch(run("studio-compare", "generate", json!({"base":"workbench"}))).await.unwrap();
    next_done(&mut events).await;
    let compare = kernel.global_plugin_view_state(STUDIO).await.unwrap();
    let group = compare["recent_media_receipts"][0]["attachments"].as_array().unwrap();
    assert_eq!(group.len(), 2);
    assert_eq!(group[0]["meta"]["provenance"]["cell_label"], "Beret");
    assert_eq!(group[0]["meta"]["provenance"]["group"], "Hat");
    assert_eq!(group[0]["meta"]["provenance"]["group_meta"], json!(["2 values", "seed 8208"]));
    assert_eq!(group[1]["meta"]["provenance"]["cell_label"], "No hat");
    assert_eq!(group[0]["meta"]["result"]["seed"], group[1]["meta"]["result"]["seed"]);
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"open","value":{"target":"item","path":"character=mira"}})).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"edit_attached_adapter","target":"item","id":"character=mira",
        "file":"fixture.safetensors","field":"scale","value":0.7})).await;
    let library = studio_view(&kernel, &addr, |state|
        state["live_state"]["detail"]["adapter_rows"][0]["scale"] == 0.7
    ).await;
    assert_eq!(library["live_state"]["detail"]["adapter_rows"][1]["words_mode"], "custom");
    let gallery = studio_query(&kernel, &mut serial, json!({"op":"gallery"})).await;
    assert!(gallery["items"].as_array().unwrap().iter().any(|row|
        row["hash"] == hash && row["provenance"]["group"].is_string() && row["provenance"]["picks"].is_null()));
    let delete = |op_id: &str, confirmed, ordinals: Value| vf_harness::kernel::plugin_views::UiCall {
        tool: "studio.delete".into(), op_id: op_id.into(), args: json!({"target":"images","ordinals":ordinals}), confirmed,
    };
    let protected = kernel.global_plugin_ui_call(STUDIO.into(), delete("studio-delete-protected", true, json!([1,4]))).await.unwrap();
    assert_eq!(protected["is_error"], true);
    assert!(protected["content"].as_str().unwrap().contains("Kept images"));
    assert_eq!(kernel.global_plugin_view_state(STUDIO).await.unwrap()["recent_media_receipts"], compare["recent_media_receipts"]);
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"keep_image","image":"#4","value":true})).await;
    let filtered = studio_query(&kernel, &mut serial, json!({"op":"gallery","kept":true})).await;
    let kept_ordinals: Vec<_> = filtered["items"].as_array().unwrap().iter()
        .map(|row| row["ordinal"].as_u64().unwrap()).collect();
    assert_eq!(kept_ordinals, [4, 1]);
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"keep_image","image":"#4","value":false})).await;
    let deleted = kernel.global_plugin_ui_call(STUDIO.into(), delete("studio-delete-unkept", true, json!([4,5]))).await.unwrap();
    assert_eq!(deleted["is_error"], false, "{deleted}");
    let after_delete = kernel.global_plugin_view_state(STUDIO).await.unwrap();
    assert!(!after_delete["recent_media_receipts"].as_array().unwrap().iter()
        .flat_map(|row| row["attachments"].as_array().unwrap()).any(|row| matches!(row["meta"]["ordinal"].as_u64(), Some(4 | 5))));

    for args in [
        json!({"target":"subject","path":"mira","subject":{"name":"Mira","series":"Harbor Tales","aliases":["Tide"]}}),
        json!({"target":"slot","path":"common","slot":{"label":"Common outfits","items":[{"id":"scarf","label":"Scarf","positive":"wool scarf"}]}}),
        json!({"target":"slot","path":"style","slot":{"include_slots":["common"],"subject_ids":["mira"]}}),
        json!({"target":"recipe","path":"portraits","recipe":{"subject_ids":["mira"]}}),
        json!({"target":"adapter","path":"film","adapter":{"file":"fixture.safetensors","subject_ids":["mira"],"aliases":["Tide film"]}}),
        json!({"target":"adapter","path":"harbor","adapter":{"file":"styles/harbor_v1.safetensors","label":"Harbor style","default_scale":0.8,
            "recommended_scale":0.7,"aliases":["Tide harbor"],"subject_ids":["mira"],"default_sets":["look"],"prompt_sets":[
                {"id":"look","label":"Harbor look","positive":"harbor fog, teal light"},{"id":"night","label":"Night","positive":"night harbor"}]}}),
        json!({"target":"block","path":"lens","block":{"name":"Film lens","overlayable":true,"positive":"35mm film, shallow focus"}}),
        json!({"target":"block","path":"window","block":{"name":"Two at the window","overlayable":true,"positive":"two figures by a window",
            "subject_ids":["mira"],"slots":[{"slot_id":"scene"}],"layout":{"regions":[
                {"id":"left","label":"Left","rect":[0,0,0.5,1],"bind":"recipe"},{"id":"right","label":"Right","rect":[0.5,0,1,1],"bind":"slot:style"}]}}}),
    ] { studio_call(&kernel, &mut serial, "save", args).await; }
    let mut library_details = serde_json::Map::new();
    for (name, target, path) in [("recipe", "recipe", "portraits"), ("slot", "slot", "style"), ("adapter", "adapter", "film"), ("adapter_offline", "adapter", "harbor"),
        ("block", "block", "window"), ("block_text", "block", "lens"), ("subject", "subject", "mira")] {
        studio_call(&kernel, &mut serial, "workbench", json!({"op":"open","value":{"target":target,"path":path}})).await;
        if name == "slot" {
            studio_call(&kernel, &mut serial, "workbench", json!({"op":"edit_field","target":"slot","id":"style","field":"show_everywhere","value":true})).await;
        }
        let state = kernel.global_plugin_view_state(STUDIO).await.unwrap();
        assert_eq!(state["live_state"]["detail"]["target"], target);
        library_details.insert(format!("studio_library_{name}"), studio_overlay(state, Some(&hash), &["counts", "changes", "detail"], false));
    }
    assert_eq!(library_details["studio_library_slot"]["live_state"]["detail"]["errors"], json!(["A slot shown in every recipe must default to None."]));
    assert_eq!(library_details["studio_library_subject"]["live_state"]["detail"]["link_rows"].as_array().unwrap().len(), 5);
    for category in ["recipes", "parts", "slots", "adapters", "subjects"] {
        let matches = studio_query(&kernel, &mut serial, json!({"op":"collection","category":category,"q":"tide"})).await;
        assert!(!matches["items"].as_array().unwrap().is_empty(), "{category}");
    }
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"switch","value":"portraits"})).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"add_part","value":"window"})).await;
    kernel.dispatch(run("studio-regions", "generate", json!({"base":"workbench"}))).await.unwrap();
    next_done(&mut events).await;
    let regions_hash = kernel.global_plugin_view_state(STUDIO).await.unwrap()["recent_media_receipts"][0]["attachments"][0]["blob_hash"]
        .as_str().unwrap().to_owned();
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"open","value":{"target":"image","path":regions_hash}})).await;
    let regions = kernel.global_plugin_view_state(STUDIO).await.unwrap();
    assert_eq!(regions["live_state"]["image"]["regions"].as_array().unwrap().len(), 4);
    library_details.insert("studio_image_regions".into(), studio_overlay(regions, Some(&hash), &["image"], false));
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"remove_part","path":"part:0"})).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"open","value":{"target":"recipe","path":"portraits"}})).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"delete_preview","target":"recipe","path":"portraits"})).await;
    let deletion = kernel.global_plugin_view_state(STUDIO).await.unwrap();
    studio_call(&kernel, &mut serial, "save", json!({"target":"slot","path":"accessory","slot":{
        "label":"Accessories","selection":"multi","default":["scarf","gloves"],"items":[
            {"id":"scarf","label":"Scarf","positive":"silk scarf"},
            {"id":"gloves","label":"Gloves","positive":"leather gloves"},
            {"id":"pin","label":"Lapel pin","positive":"silver pin"}
        ]
    }})).await;
    studio_call(&kernel, &mut serial, "save", json!({"target":"recipe","path":"accessories","recipe":{
        "name":"Accessories","slots":[{"slot_id":"accessory"}]
    }})).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"switch","value":"accessories"})).await;
    let multi = studio_view(&kernel, &addr, |state|
        state["live_state"]["workbench"]["rows"][0]["row_kind"] == "multi"
    ).await;
    kernel.dispatch(KernelCommand::Prompt {
        addr: addr.clone(), op: OpId("studio-agent-edit".into()), content: vec![ContentPart::Text {
            text: json!({"studio_fixture_edit":true,"target":"item","path":"Scene / Rainy café",
                "item":{"positive":"muted window light"}}).to_string(),
        }], expected_head: None, turn_key: None, plan_implement: false,
    }).await.unwrap();
    next_done(&mut events).await;
    let agent = studio_view(&kernel, &addr, |state| state["live_state"]["changes"][0]["caller"] == "Agent").await;
    let change_id = agent["live_state"]["changes"][0]["id"].clone();
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"open_change","value":change_id})).await;
    let agent = kernel.global_plugin_view_state(STUDIO).await.unwrap();
    assert_eq!(agent["live_state"]["change"]["title"], "Scene / Rainy café");
    assert_eq!(agent["live_state"]["change"]["content"],
        "- Positive words: window light\n+ Positive words: muted window light");

    let docs = kernel.plugin_documents(STUDIO, None).unwrap();
    for i in 0..65 {
        docs.put("workbench", &format!("draft-collision-{i}"), None,
            json!({"adapter_overrides":{"fixture.safetensors":{"scale":0.8}}})).unwrap();
    }
    backend.adapter_renamed.store(true, std::sync::atomic::Ordering::Relaxed);
    let profile_before = docs.get("adapters", "film").unwrap().unwrap();
    let relink = kernel.global_plugin_ui_call(STUDIO.into(), vf_harness::kernel::plugin_views::UiCall {
        tool: "studio.save".into(), op_id: "over-limit-relink".into(),
        args: json!({"target":"adapter","path":"film","adapter":{"relink_to":"fixture-renamed.safetensors"}}),
        confirmed: false,
    }).await.unwrap();
    assert_eq!(relink["is_error"], true, "{relink}");
    assert!(relink["content"].as_str().unwrap().contains("atomic limit is 64"));
    assert_eq!(docs.get("adapters", "film").unwrap().unwrap(), profile_before);
    assert!(docs.get("workbench", "draft-collision-0").unwrap().unwrap().value
        ["adapter_overrides"].get("fixture.safetensors").is_some());

    let unknown = kernel.global_plugin_ui_call(STUDIO.into(), vf_harness::kernel::plugin_views::UiCall {
        tool: "studio.save".into(), op_id: "unknown-recipe-field".into(),
        args: json!({"target":"recipe","recipe":{"name":"Dusk","description":"warm dusk street"}}),
        confirmed: true,
    }).await.unwrap();
    assert_eq!(unknown["is_error"], true, "{unknown}");
    assert!(unknown["content"].as_str().unwrap().contains(
        "Unknown recipe field(s): description. Allowed: id, name, model, sequence, prefix, slots"), "{unknown}");
    assert!(docs.get("recipes", "dusk").unwrap().is_none());
    let entry = kernel.global_plugin_ui_call(STUDIO.into(), vf_harness::kernel::plugin_views::UiCall {
        tool: "studio.save".into(), op_id: "unknown-sequence-field".into(),
        args: json!({"target":"recipe","recipe":{"name":"Dusk","sequence":[{"kind":"inline","prompt":"warm dusk street"}]}}),
        confirmed: true,
    }).await.unwrap();
    assert_eq!(entry["is_error"], true, "{entry}");
    assert!(entry["content"].as_str().unwrap().contains(
        "Unknown inline sequence entry field(s): prompt. Allowed: kind, join_before, neg_join_before, allow_repeat, id, label, positive"), "{entry}");
    assert!(docs.get("recipes", "dusk").unwrap().is_none());
    studio_call(&kernel, &mut serial, "save", json!({"target":"recipe","recipe":{"name":"Dusk","sequence":[
        {"kind":"inline","positive":"warm dusk street"},{"kind":"slot","slot_id":"scene"},{"kind":"run_prompt"}
    ]}})).await;
    let read = studio_call(&kernel, &mut serial, "read", json!({"section":"recipes","path":"Dusk"})).await;
    let read = read["content"].as_str().unwrap();
    assert!(read.contains("  Text: warm dusk street\n  Slot · Scene") && read.ends_with("  This run"), "{read}");

    let ha = reference_view(&kernel, &addr, HOME,
        async || kernel.plugin_view_state(&addr.session, HOME).await,
        |state| state["recent_records"]["events"].as_array().is_some_and(|rows| rows.len() == 64),
    ).await;
    let mut plugins = kernel.snapshot(&addr).unwrap().plugins;
    for plugin in &mut plugins {
        let entry = plugin.as_object_mut().unwrap();
        entry.remove("plugin_path");
        entry.remove("manifest_path");
    }
    kernel.shutdown().await;
    let (real_scale, precision, draft) = tokio::join!(
        Box::pin(real_scale_studio(home.clone())), Box::pin(precision_studio(&home)), Box::pin(draft_studio(&home)));

    let mut view_state = json!({"home-assistant":ha, "image-studio":canonical_studio_state(kept, None, demo_color)});
    for state in view_state.as_object_mut().unwrap().values_mut() {
        state.as_object_mut().unwrap().remove("live_state_seq");
    }
    let mut overlays = json!({
        "gallery": studio_overlay(compare.clone(), Some(&hash), &[], true),
        "gallery_empty": studio_overlay(gallery_empty, None, &["workbench", "counts", "changes"], true),
        "studio_fixed": studio_overlay(fixed, Some(&hash), &["workbench"], false),
        "studio_pinned": studio_overlay(pinned, Some(&hash), &["workbench"], false),
        "studio_blocked": studio_overlay(blocked, Some(&hash), &["workbench"], false),
        "studio_compare": studio_overlay(compare, Some(&hash), &["workbench"], true),
        "studio_library": studio_overlay(library, Some(&hash), &["counts", "changes", "detail"], false),
        "studio_library_delete": studio_overlay(deletion, Some(&hash), &["counts", "changes", "detail", "delete_preview"], false),
        "studio_library_agent": studio_overlay(agent, Some(&hash), &["counts", "changes", "detail", "change"], false),
        "studio_multi": studio_overlay(multi, Some(&hash), &["workbench"], false),
        "studio_image": studio_overlay(image, Some(&hash), &["image"], false),
        "studio_restored": studio_overlay(restored, Some(&hash), &["workbench"], false),
        "offline": {"service_health": {"state": "starting"}},
        "isolated": {"service_health": {"state":"quarantined", "crash_count":5, "span_s":21,
            "reason":"service exited", "stderr":""}}
    });
    for (name, mut tasks) in ["studio_loading", "studio_denoising", "studio_upscaling"].into_iter().zip(progress) {
        canonical_tasks(&mut tasks, 99);
        overlays[name] = json!({"active_tasks":tasks});
    }
    overlays.as_object_mut().unwrap().extend(library_details);
    overlays.as_object_mut().unwrap().extend(real_scale);
    overlays.as_object_mut().unwrap().extend(precision);
    overlays.as_object_mut().unwrap().extend(draft);
    let local = json!({"value":0.75,"mount":"outfit","group":"film","add_adapter":true,
        "new_recipe":true,"new_slot":true,"new_adapter":true,"new_part":true,"new_subject":true,"rename":true,"save_recipe":true,
        "file_query":"r12","order":"slot:style","order_add":"part"});
    let studio = &view_state[STUDIO];
    let views = &global["manifest"]["views"];
    let image = "a0".repeat(32);
    let mut expr_cache = ExprParseCache::default();
    assert_studio_bindings(views, studio, &local, &image, &mut expr_cache);
    for (name, overlay) in overlays.as_object().unwrap() {
        if name.starts_with("studio_rs") {
            let base = apply_reference_overlay(studio, &overlays["studio_rs"]);
            let state = apply_reference_overlay(&base, overlay);
            assert_studio_bindings(views, &state, &local, &real_scale_hash(&json!({"meta":{"ordinal":5}})), &mut expr_cache);
            continue;
        }
        let state = apply_reference_overlay(studio, overlay);
        assert_studio_bindings(views, &state, &local, &image, &mut expr_cache);
    }
    let home = plugins.iter().find(|entry| entry["plugin_id"] == HOME).unwrap();
    let views = home["views"].as_array().unwrap();
    assert_eq!(views.len(), 3);
    for overlay in [json!({}), overlays["offline"].clone(), overlays["isolated"].clone()] {
        let state = apply_reference_overlay(&view_state[HOME], &overlay);
        for view in views {
            let param = view["param"].as_str().map(|_| "lock.front_door");
            assert_reference_bindings(view, &state, param, &local, None, &mut expr_cache);
        }
    }
    let rendered = format!("{}\n", serde_json::to_string_pretty(&json!({
        "plugins": plugins, "global_plugins": [global], "view_state": view_state, "overlays": overlays,
    })).unwrap());
    let fixture = "reference-plugins.json";
    if let Some(dir) = std::env::var_os("VF_PLUGIN_FIXTURE_DIR") {
        std::fs::write(PathBuf::from(dir).join(fixture), rendered).unwrap();
    } else {
        assert_eq!(rendered, include_str!("../../../web/fixtures/plugins/reference-plugins.json"), "{fixture}");
    }
}

fn studio_modules() -> Vec<(String, String)> {
    let studio_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../plugins/image-studio");
    let manifest_text = std::fs::read_to_string(studio_dir.join("plugin.toml")).unwrap();
    let manifest: toml::Value = toml::from_str(&manifest_text).unwrap();
    let entries: Vec<String> = manifest["entries"]
        .as_array()
        .expect("image-studio plugin.toml must list entries")
        .iter()
        .map(|value| value.as_str().expect("entry path must be a string").to_owned())
        .collect();
    let mut on_disk: std::collections::BTreeSet<String> = std::fs::read_dir(studio_dir.join("src"))
        .unwrap()
        .map(|entry| {
            let name = entry.unwrap().file_name().into_string().unwrap();
            format!("src/{name}")
        })
        .filter(|path| path.ends_with(".js"))
        .collect();
    let listed: std::collections::BTreeSet<String> = entries.iter().cloned().collect();
    assert_eq!(
        listed, on_disk,
        "plugins/image-studio/plugin.toml entries must match plugins/image-studio/src/*.js"
    );
    on_disk.clear();
    entries
        .into_iter()
        .map(|rel| {
            let body = std::fs::read_to_string(studio_dir.join(&rel)).unwrap();
            (rel, body)
        })
        .collect()
}

fn write_studio_plugin(dir: &Path, prefix_first: &str) {
    std::fs::create_dir_all(dir.join("src")).unwrap();
    std::fs::write(dir.join("plugin.toml"), include_str!("../../../plugins/image-studio/plugin.toml")).unwrap();
    for (index, (rel, body)) in studio_modules().into_iter().enumerate() {
        let text = if index == 0 && !prefix_first.is_empty() {
            format!("{prefix_first}{body}")
        } else {
            body
        };
        std::fs::write(dir.join(rel), text).unwrap();
    }
}

const STUDIO_SOURCES: [&str; 8] = ["workbench", "counts", "changes", "detail",
    "change", "dismissed", "image", "delete_preview"];

/// Ordinal `n` of a real-scale run shows the square demo image `f{n - 1}` (hex). A portrait run shows `e0`.
/// The second model's images after the portrait show `d{n - 18}`.
fn real_scale_hash(image: &Value) -> String {
    let size = &image["meta"]["result"]["effective"];
    if size["width"].as_u64() < size["height"].as_u64() { return "e0".repeat(32); }
    let ordinal = image["meta"]["ordinal"].as_u64().unwrap_or(0);
    if ordinal >= 18 { return format!("d{:x}", ordinal - 18).repeat(32); }
    format!("f{:x}", (ordinal.saturating_sub(1)) % 16).repeat(32)
}

/// Gives in-flight tasks and their pending items the call ID `call` and fixed session details.
fn canonical_tasks(tasks: &mut Value, call: i64) {
    for task in tasks.as_array_mut().unwrap() {
        task["call_node_id"] = json!(call);
        task["started_ms"] = json!(100);
        task["session_uid"] = json!("studio-fixture");
        for item in task["items"].as_array_mut().into_iter().flatten() {
            item["call_node_id"] = json!(call);
        }
    }
}

async fn start_studio(kernel: &SessionKernel, addr: &SessionAddr, serial: &mut u32, op: &str, count: u32) {
    studio_call(kernel, serial, "workbench", json!({"op":"set_param","field":"count","value":count})).await;
    kernel.dispatch(KernelCommand::RunPluginTool {
        addr: addr.clone(), op: OpId(op.into()), plugin: STUDIO.into(), tool: "studio.generate".into(),
        summary: "Generate a studio image".into(), args: json!({"base":"workbench"}),
    }).await.unwrap();
}

async fn run_studio(kernel: &SessionKernel, addr: &SessionAddr, events: &mut vf_harness::kernel::EventStream,
    serial: &mut u32, op: &str, count: u32)
{
    start_studio(kernel, addr, serial, op, count).await;
    next_done(events).await;
}

async fn start_scripted_studio(data: &Path, root: PathBuf, backend: Scripted)
    -> (SessionKernel, SessionAddr, Arc<Scripted>, vf_harness::kernel::EventStream)
{
    std::fs::create_dir_all(data).unwrap();
    std::fs::create_dir_all(&root).unwrap();
    let trust = Arc::new(TrustStore::json_file(data.join("plugin-trust.json")).unwrap());
    let host = PluginHost::for_workspaces(trust).with_js_worker(env!("CARGO_BIN_EXE_vesperforge-harness"));
    let backend = Arc::new(backend);
    let kernel = SessionKernel::start_with_plugin_host(KernelConfig {
        data_dir: data.to_owned(), model: backend.clone(), streams: None, log_poll: None,
        registry: Arc::new(Registry::new(builtin::core_contributions(PermissionMode::FullAccess))),
    }, Arc::new(host)).unwrap();
    let addr = kernel.open(root, HostInjection::default()).await.unwrap();
    let events = kernel.subscribe(&addr, Cursor::Live).unwrap();
    (kernel, addr, backend, events)
}

/// Builds the library and runs that a person has after some weeks of use: 257 adapter files with one in use,
/// three recipes and sixteen images. Each overlay applies on top of `studio_rs`.
async fn real_scale_studio(home: PathBuf) -> serde_json::Map<String, Value> {
    let data = home.join("data-real-scale");
    let (kernel, addr, backend, mut events) = start_scripted_studio(&data, home.join("workspace-real-scale"),
        Scripted { distinct_images: true, real_scale: true, ..Scripted::default() }).await;
    studio_view(&kernel, &addr, |state| state["live_state"]["counts"]["adapters"] == 257).await;
    let mut serial = 0;
    studio_call(&kernel, &mut serial, "save", json!({"target":"block","path":"coat-fabric","block":{
        "name":"Raincoat fabric","kind":"fragment","positive":"yellow rain coat"
    }})).await;
    studio_call(&kernel, &mut serial, "save", json!({"target":"adapter","path":"r12-style","adapter":{
        "file":"r12-style.safetensors","label":"Harbor Style","default_scale":0.7
    }})).await;
    studio_call(&kernel, &mut serial, "save", json!({"target":"slot","path":"outfit","slot":{
        "label":"Outfit","default":["coat"],"allow_none":false,"items":[
            {"id":"coat","label":"Rain coat","blocks":["coat-fabric"]},
            {"id":"cape","label":"Cape","positive":"navy wool cape"}
        ]
    }})).await;
    studio_call(&kernel, &mut serial, "save", json!({"target":"recipe","path":"r12","recipe":{
        "name":"R12 Harbor","model":REAL_SCALE_MODEL,
        "prefix":{"positive":"harbor at dusk","negative":"雪, 山","loras":[{"file":"r12-style.safetensors","scale":0.7}]},
        "slots":[{"slot_id":"outfit"}],"params":{"width":1024,"height":1024,"cfg":1}
    }})).await;
    for (id, name, prompt, aspect) in [("pier", "Pier Study", "wooden pier at noon", "3:4"), ("ferry", "Night Ferry", "ferry deck at night", "16:9")] {
        studio_call(&kernel, &mut serial, "save", json!({"target":"recipe","path":id,"recipe":{
            "name":name,"model":REAL_SCALE_MODEL,"prefix":{"positive":prompt},"params":{"aspect":aspect}
        }})).await;
    }
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"switch","value":"r12"})).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"prompt","value":"A courier waits by the crane"})).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"set_pick","path":"Outfit","value":"cape"})).await;
    run_studio(&kernel, &addr, &mut events, &mut serial, "rs-two", 2).await;
    let two = kernel.global_plugin_view_state(STUDIO).await.unwrap();
    let tiles = two["recent_media_receipts"][0]["attachments"].as_array().unwrap();
    assert_eq!(tiles.len(), 2);
    assert_eq!(tiles[0]["meta"]["provenance"]["cell_label"], "Cape");
    assert_eq!(tiles[0]["meta"]["provenance"]["group_meta"][0], "");
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"reset_pick","path":"outfit"})).await;
    run_studio(&kernel, &addr, &mut events, &mut serial, "rs-one", 1).await;
    let one = kernel.global_plugin_view_state(STUDIO).await.unwrap();
    run_studio(&kernel, &addr, &mut events, &mut serial, "rs-again", 1).await;
    let twice = kernel.global_plugin_view_state(STUDIO).await.unwrap();
    assert_eq!(twice["recent_media_receipts"][0]["attachments"][0]["meta"]["provenance"]["group"],
        twice["recent_media_receipts"][1]["attachments"][0]["meta"]["provenance"]["group"]);
    // The next batch stays at its first denoising step until the view has read it.
    *backend.stages.lock().unwrap() = vec![json!({"stage":"denoising","step":12,"total_steps":28}); 1000].into();
    start_studio(&kernel, &addr, &mut serial, "rs-four", 4).await;
    let generating = studio_view(&kernel, &addr, |state| state["active_tasks"][0]["stage"] == "denoising").await;
    let pending_strip = studio_call(&kernel, &mut serial, "query",
        json!({"op":"strip","limit":50,"tasks":generating["active_tasks"]})).await;
    backend.stages.lock().unwrap().clear();
    next_done(&mut events).await;
    let four = kernel.global_plugin_view_state(STUDIO).await.unwrap();
    let strip = studio_call(&kernel, &mut serial, "query", json!({"op":"strip","limit":50})).await;
    let strip: Value = serde_json::from_str(strip["content"].as_str().unwrap()).unwrap();
    let pending = generating["active_tasks"][0]["items"].as_array().unwrap();
    assert_eq!(pending.len(), 4);
    assert!(pending.iter().enumerate().all(|(slot, item)| item["pending"] == true && item["slot"] == slot
        && item["width"] == 1024 && item["height"] == 1024 && item["meta"]["provenance"]["group"] == "R12 Harbor"));
    assert_eq!(generating["recent_media_receipts"], twice["recent_media_receipts"]);
    let landed = &four["recent_media_receipts"][0];
    assert_eq!(landed["call_node_id"], generating["active_tasks"][0]["call_node_id"]);
    assert!(landed["attachments"].as_array().unwrap().iter().all(|image| image["call_node_id"] == landed["call_node_id"]));
    for (id, prompt) in [("pier", "Gulls over the pier"), ("ferry", "Lanterns on the deck")] {
        studio_call(&kernel, &mut serial, "workbench", json!({"op":"switch","value":id})).await;
        studio_call(&kernel, &mut serial, "workbench", json!({"op":"prompt","value":prompt})).await;
        run_studio(&kernel, &addr, &mut events, &mut serial, &format!("rs-{id}"), 4).await;
    }
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"switch","value":"r12"})).await;
    let full = studio_view(&kernel, &addr, |state| {
        let live = &state["live_state"];
        live["workbench"]["recipe_id"] == "r12" && live["detail"]["key"] == "r12"
            && live["workbench"]["controls"]["params"]["count"] == 4
    }).await;
    {
        let sql = rusqlite::Connection::open(data.join("harness.sqlite")).unwrap();
        for (index, receipt) in full["recent_media_receipts"].as_array().unwrap().iter().enumerate() {
            sql.execute("UPDATE plugin_receipt_index SET created_ms=?1 WHERE call_node_id=?2",
                [1_735_689_600_000_i64 - (index / 2) as i64 * 86_400_000, receipt["call_node_id"].as_i64().unwrap()]).unwrap();
        }
    }
    for image in ["#16", "#15"] {
        studio_call(&kernel, &mut serial, "workbench", json!({"op":"keep_image","image":image,"value":true})).await;
    }
    let gallery_page = studio_query(&kernel, &mut serial, json!({"op":"gallery"})).await;
    assert_eq!(gallery_page["items"].as_array().unwrap().iter().filter(|row| row["starred"] == true).count(), 2);
    let gallery_kept = studio_query(&kernel, &mut serial, json!({"op":"gallery","kept":true})).await;
    let recipes_page = studio_query(&kernel, &mut serial, json!({"op":"collection","category":"recipes"})).await;
    let live = &full["live_state"];
    assert_eq!(live["workbench"]["controls"]["size_choice"], "1:1");
    assert_eq!(live["workbench"]["controls"]["single_model"], REAL_SCALE_MODEL);
    assert!(live["workbench"].to_string().len() < 24 * 1024);
    let files = studio_query(&kernel, &mut serial, json!({"op":"collection","category":"adapters"})).await;
    assert_eq!(files["total"], 257);
    let style = studio_query(&kernel, &mut serial, json!({"op":"collection","category":"adapters","q":"r12-style"})).await;
    assert_eq!(style["items"][0]["uses"], 1);
    assert_eq!(live["detail"]["auto"], true);
    assert_eq!(full["recent_media_receipts"].as_array().unwrap().iter()
        .map(|row| row["attachments"].as_array().unwrap().len()).sum::<usize>(), 16);
    for source in ["workbench", "counts", "detail"] {
        assert!(live[source].to_string().len() <= vf_harness_proto::limits::MAX_PLUGIN_LIVE_STATE_BYTES, "{source} exceeds a state publish");
    }
    studio_call(&kernel, &mut serial, "save", json!({"target":"recipe","path":"r12","recipe":{
        "prefix":{"positive":"harbor after sunrise"}
    }})).await;
    studio_call(&kernel, &mut serial, "save", json!({"target":"block","path":"coat-fabric","block":{
        "positive":"red rain coat"
    }})).await;
    studio_call(&kernel, &mut serial, "save", json!({"target":"adapter","path":"r12-style","adapter":{
        "default_scale":0.8
    }})).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"open","value":{"target":"image","path":"#5","filters":{}}})).await;
    let opened = studio_view(&kernel, &addr, |state| state["live_state"]["image"]["ref"] == "#5").await;
    let changes = &opened["live_state"]["image"]["changed_since"];
    assert_eq!(each(changes, "/previous_value"), ["harbor at dusk", "yellow rain coat", "0.7"]);
    assert_eq!(opened["live_state"]["image"]["viewer_index"], 0);
    assert_eq!(opened["live_state"]["image"]["negative_segments"][0]["cut_from_byte"], 3);
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"set_size","value":"3:4"})).await;
    run_studio(&kernel, &addr, &mut events, &mut serial, "rs-portrait", 1).await;
    let portrait = studio_view(&kernel, &addr, |state|
        state["live_state"]["workbench"]["controls"]["size_choice"] == "3:4"
            && state["recent_media_receipts"][0]["attachments"][0]["meta"]["ordinal"] == 17).await;
    let tall = &portrait["recent_media_receipts"][0]["attachments"][0]["meta"]["result"]["effective"];
    assert_eq!([&tall["width"], &tall["height"]], [&json!(768), &json!(1024)]);
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"set_size","value":"Custom"})).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"set_param","field":"width","value":1000})).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"set_param","field":"height","value":1400})).await;
    let custom = studio_view(&kernel, &addr, |state| {
        let controls = &state["live_state"]["workbench"]["controls"];
        controls["size_choice"] == "Custom" && controls["params"]["height"] == 1400
    }).await;
    // A second image model ends the single-model view: the gallery offers a model filter and names each group's model.
    backend.second_model.store(true, Ordering::Relaxed);
    studio_call(&kernel, &mut serial, "save", json!({"target":"recipe","path":"lamp","recipe":{
        "name":"Lamp Study","model":REAL_SCALE_SECOND_MODEL,"prefix":{"positive":"lighthouse lamp"},"params":{"aspect":"1:1"}
    }})).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"switch","value":"lamp"})).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"prompt","value":"Fog rolls past the lamp"})).await;
    run_studio(&kernel, &addr, &mut events, &mut serial, "rs-models", 2).await;
    let models = studio_view(&kernel, &addr, |state| {
        let latest = &state["recent_media_receipts"][0]["attachments"];
        state["live_state"]["workbench"]["controls"]["single_model"].is_null()
            && latest.as_array().is_some_and(|images| images.len() == 2) && latest[0]["meta"]["ordinal"] == 18
    }).await;
    assert_eq!(models["recent_media_receipts"][0]["attachments"][0]["meta"]["result"]["effective"]["model"],
        REAL_SCALE_SECOND_MODEL);
    assert_eq!(models["live_state"]["counts"]["models"], 2);
    backend.create_pressure.store(true, Ordering::Relaxed);
    let (narrow, blocked) = create_pressure(&kernel, &addr, &mut serial).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"switch","value":"licia-moss"})).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"set_adapter","file":"missing-portrait.safetensors","value":{"weights":true}})).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"remove_adapter","file":"catalog-000.safetensors"})).await;
    let recovery = studio_view(&kernel, &addr, |state| {
        let rows = state["live_state"]["workbench"]["adapter_rows"].as_array();
        rows.is_some_and(|rows| rows.iter().any(|row| row["row_kind"] == "missing")
            && rows.iter().any(|row| row["removed"] == true))
    }).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"clear_draft"})).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"set_param","field":"seed","value":7301})).await;
    let save_before = studio_view(&kernel, &addr, |state| state["live_state"]["workbench"]["can_save_defaults"] == true).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"save"})).await;
    let save_after = studio_view(&kernel, &addr, |state| {
        state["live_state"]["workbench"]["can_save_defaults"] == false &&
            state["live_state"]["workbench"]["controls"]["params"]["seed"] == 7301 &&
            state["live_state"]["detail"]["asset"]["params"]["seed"] == 7301
    }).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"open_drawer","value":{"route":"recipe:licia-moss"}})).await;
    let drawer = studio_view(&kernel, &addr, |state| state["live_state"]["drawer"]["route"] == "recipe:licia-moss").await;
    let picker = studio_call(&kernel, &mut serial, "query", json!({
        "op":"picker","category":"recipes","scope":"recipe","group_by":"subject","selected":"licia-moss","limit":50
    })).await;
    let pressure_strip = studio_call(&kernel, &mut serial, "query", json!({"op":"strip","limit":50})).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"close_drawer"})).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"set_param","field":"count","value":4})).await;
    *backend.stages.lock().unwrap() = vec![json!({"stage":"denoising","step":12,"total_steps":28}); 20].into();
    let app = vf_harness::front::web::router(kernel.clone());
    let (status, task) = host_request(&app, "POST", "/v1/plugins/image-studio/tasks", json!({
        "op_id":"fixture-create-running","tool":"studio.generate","args":{"base":"workbench"}
    })).await;
    assert_eq!(status, StatusCode::OK, "{task}");
    let running = studio_view(&kernel, &addr, |state| state["active_tasks"][0]["stage"] == "denoising"
        && state["active_tasks"][0]["task_id"] == task["task_id"]).await;
    let running_strip = studio_call(&kernel, &mut serial, "query",
        json!({"op":"strip","limit":50,"tasks":running["active_tasks"]})).await;
    let cancel_path = format!("/v1/plugins/image-studio/tasks/{}/cancel", task["task_id"].as_str().unwrap());
    host_request(&app, "POST", &cancel_path, json!({})).await;
    let docs = kernel.plugin_documents(STUDIO, None).unwrap();
    for i in 0..2000 {
        let id = format!("harbor-part-{i:04}");
        docs.put("blocks", &id, None, json!({"id":id,"schema":1,"name":format!("Harbor part {i:04}"),
            "kind":"scene","positive":"Harbor lanterns","overlayable":true})).unwrap();
    }
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"open","value":{"route":"block:harbor-part-0000"}})).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"refresh"})).await;
    let parts = studio_view(&kernel, &addr, |state| {
        let live = &state["live_state"];
        live["detail"]["path"] == "harbor-part-0000" && live["counts"]["parts"].as_u64().unwrap_or_default() >= 2000
    }).await;
    let mut parts_pages = Vec::new();
    let mut args = json!({"op":"collection","category":"parts","q":"Harbor part","limit":50,"refresh":true});
    loop {
        let found = studio_query(&kernel, &mut serial, args.clone()).await;
        args["refresh"] = json!(false);
        args["cursor"] = found["next_cursor"].clone();
        parts_pages.push(fixture_query(found));
        if args["cursor"].is_null() { break; }
    }
    assert_eq!(parts_pages.last().unwrap()["items"][49]["id"], "harbor-part-1999");

    studio_call(&kernel, &mut serial, "workbench", json!({"op":"fill_preview","ids":["r12-style.safetensors"]})).await;
    let fill = studio_view(&kernel, &addr, |state| state["live_state"]["fill"]["count"].is_number()).await;
    let (sparse, twins) = studio_gallery_pressure(&kernel, &data, &mut serial).await;
    kernel.shutdown().await;

    let overlay = |state: Value, sources: &[&str], media: bool| {
        real_scale_overlay(canonical_studio_state(state, None, real_scale_hash), sources, media)
    };
    let mut overlays = serde_json::Map::new();
    let mut base = overlay(full, &STUDIO_SOURCES, true);
    base["demo_gallery"] = canonical_gallery(gallery_page, &base["recent_media_receipts"]);
    base["demo_kept"] = canonical_gallery(gallery_kept, &base["recent_media_receipts"]);
    base["demo_collection"] = fixture_query(recipes_page);
    overlays.insert("studio_rs".into(), base);
    let mut library = overlay(parts, &["counts", "detail"], false);
    library["demo_collection_pages"] = json!(parts_pages);
    overlays.insert("studio_rs_library_pressure".into(), library);
    for (name, state) in [("studio_rs_two", two), ("studio_rs_one", one), ("studio_rs_twice", twice), ("studio_rs_four", four)] {
        overlays.insert(name.into(), overlay(state, &[], true));
    }
    overlays.insert("studio_rs_image".into(), overlay(opened, &["image"], false));
    overlays.insert("studio_rs_files".into(), json!({"demo_collection":fixture_query(files)}));
    overlays.insert("studio_rs_fill".into(), overlay(fill, &["fill"], false));
    overlays.insert("studio_rs_portrait".into(), overlay(portrait, &["workbench"], true));
    // The pending batch takes the ID its receipt gets: its first ordinal follows the four images before it.
    let mut tasks = generating["active_tasks"].clone();
    canonical_tasks(&mut tasks, 1005);
    let mut generating = overlay(generating, &[], true);
    generating["active_tasks"] = tasks;
    overlays.insert("studio_rs_sparse".into(), json!({"demo_gallery_pages":sparse}));
    overlays.insert("studio_rs_twins".into(), json!({"demo_gallery":twins}));
    overlays.insert("studio_rs_generating".into(), generating);
    overlays.insert("studio_rs_custom".into(), overlay(custom, &["workbench"], false));
    overlays.insert("studio_rs_models".into(), overlay(models, &["workbench", "counts"], true));
    let query_data = |reply: Value| serde_json::from_str::<Value>(reply["content"].as_str().unwrap()).unwrap();
    let pressure_strip = canonical_strip(query_data(pressure_strip));
    for (name, state) in [
        ("studio_rs_narrow", narrow),
        ("studio_rs_blocked", blocked),
        ("studio_rs_recovery", recovery),
        ("studio_rs_save_before", save_before),
        ("studio_rs_save_after", save_after.clone()),
        ("studio_rs_picker", save_after),
        ("studio_rs_drawer", drawer),
    ] {
        let mut page = overlay(state, &["workbench", "drawer", "detail"], true);
        page["demo_strip"] = pressure_strip.clone();
        overlays.insert(name.into(), page);
    }
    let mut picker = query_data(picker);
    picker.as_object_mut().unwrap().remove("rev");
    overlays.get_mut("studio_rs_picker").unwrap()["demo_picker"] = picker;
    overlays.get_mut("studio_rs_generating").unwrap()["demo_strip"] = canonical_strip(query_data(pending_strip));
    let mut running_tasks = running["active_tasks"].clone();
    canonical_tasks(&mut running_tasks, 1020);
    let mut running = overlay(running, &["workbench"], true);
    running["active_tasks"] = running_tasks;
    running["demo_strip"] = canonical_strip(query_data(running_strip));
    let task_id = task["task_id"].as_str().unwrap();
    let running = serde_json::from_str(&running.to_string().replace(task_id, "studio-fixture-task")).unwrap();
    overlays.insert("studio_rs_running".into(), running);
    overlays.get_mut("studio_rs_four").unwrap()["demo_strip"] = canonical_strip(strip);
    overlays
}

/// Starts a studio with recipe `harbor` of a model with precision modes on the stage and recipe `pier` of a model
/// without them.
async fn start_precision_studio(data: &Path, root: PathBuf)
    -> (SessionKernel, SessionAddr, Arc<Scripted>, vf_harness::kernel::EventStream, u32)
{
    let (kernel, addr, backend, events) = start_scripted_studio(data, root, Scripted {
        distinct_images: true, real_scale: true, precision: true, ..Scripted::default()
    }).await;
    studio_view(&kernel, &addr, |state| state["live_state"]["counts"]["models"] == 2).await;
    let mut serial = 0;
    for (id, name, model, prompt) in [
        ("harbor", "Harbor Light", "moss-image", "harbor at dusk"), ("pier", "Pier Study", "krea-2", "wooden pier at noon"),
    ] {
        studio_call(&kernel, &mut serial, "save", json!({"target":"recipe","path":id,"recipe":{
            "name":name,"model":model,"prefix":{"positive":prompt},"params":{"aspect":"1:1","upscale":"upscale-2x"}
        }})).await;
    }
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"switch","value":"harbor"})).await;
    (kernel, addr, backend, events, serial)
}

#[cfg(unix)]
#[tokio::test]
async fn veryfast_is_a_fourth_precision_and_makes_no_draft() {
    const CHILD: &str = "VF_TEST_VERYFAST_HOME";
    let Some(home) = std::env::var_os(CHILD).map(PathBuf::from) else {
        let dir = tempfile::tempdir().unwrap();
        let mut child = tokio::process::Command::new(std::env::current_exe().unwrap());
        child.args(["--exact", "veryfast_is_a_fourth_precision_and_makes_no_draft", "--nocapture"])
            .env(CHILD, dir.path()).env("VESPERFORGE_HOME", dir.path())
            .env("RUST_MIN_STACK", (16 << 20).to_string())
            .kill_on_drop(true);
        let output = tokio::time::timeout(Duration::from_secs(120), child.output()).await
            .expect("veryfast subprocess did not exit").unwrap();
        assert_child_passed(&output);
        return;
    };
    write_studio_plugin(&home.join("plugins").join(STUDIO), "");
    let (kernel, addr, backend, mut events, mut serial) =
        start_precision_studio(&home.join("data"), home.join("workspace")).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"set_param","field":"precision","value":"veryfast"})).await;
    run_studio(&kernel, &addr, &mut events, &mut serial, "veryfast", 1).await;
    let state = studio_view(&kernel, &addr, |state| {
        state["recent_media_receipts"][0]["attachments"][0]["meta"]["ordinal"] == 1
            && state["live_state"]["workbench"]["fixed_message"] == "Veryfast · 15 steps"
    }).await;
    let workbench = &state["live_state"]["workbench"];
    assert_eq!(each(&workbench["controls"]["precision_options"], "/value"), ["exact", "auto", "fast", "veryfast"]);
    assert_eq!([&workbench["tier"], &workbench["skip_upscale_once"]], [&Value::Null, &json!(false)]);
    assert!(state["recent_media_receipts"][0]["attachments"][0]["meta"]["provenance"].get("draft").is_none());
    studio_call(&kernel, &mut serial, "workbench",
        json!({"op":"open","value":{"target":"image","path":"#1","filters":{}}})).await;
    let image = studio_view(&kernel, &addr, |state| state["live_state"]["image"]["ref"] == "#1").await;
    assert_eq!([&image["live_state"]["image"]["draft"], &image["live_state"]["image"]["precision"]],
        [&json!(false), &json!("Veryfast")], "the page offers Vary, not Refine");
    let sent = backend.submitted.lock().unwrap().clone();
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0]["precision"], "veryfast");
    assert_eq!(sent[0]["post_processors"], json!([{"type":"upscale","weights":"upscale-2x"}]));
    kernel.shutdown().await;
}

/// A recipe of a model with precision modes makes two images with each of two modes, and another uses a model
/// without modes. Each overlay applies on top of `studio_rs`.
async fn precision_studio(home: &Path) -> serde_json::Map<String, Value> {
    let data = home.join("data-precision");
    let (kernel, addr, backend, mut events, mut serial) =
        start_precision_studio(&data, home.join("workspace-precision")).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"prompt","value":"A courier waits by the crane"})).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"set_param","field":"precision","value":"fast"})).await;
    run_studio(&kernel, &addr, &mut events, &mut serial, "precision-fast", 2).await;
    let fast = studio_view(&kernel, &addr, |state| {
        state["recent_media_receipts"][0]["attachments"][1]["meta"]["ordinal"] == 2
            && state["live_state"]["workbench"]["fixed_message"] == "Fast · 30 steps"
    }).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"set_param","field":"precision","value":"veryfast"})).await;
    run_studio(&kernel, &addr, &mut events, &mut serial, "precision-veryfast", 2).await;
    let sent: Vec<_> = backend.submitted.lock().unwrap().iter().map(|request| (request["precision"].clone(),
        ["steps", "sampler"].map(|key| request.get(key).is_some()), request["post_processors"].is_array())).collect();
    assert_eq!(sent, ["fast", "fast", "veryfast", "veryfast"].map(|precision| (json!(precision), [false, false], true)));
    rusqlite::Connection::open(data.join("harness.sqlite")).unwrap()
        .execute("UPDATE plugin_receipt_index SET created_ms=1735689600000", []).unwrap();
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"keep_image","image":"#4","value":true})).await;
    let strip = studio_query(&kernel, &mut serial, json!({"op":"strip","limit":50})).await;
    let gallery = studio_query(&kernel, &mut serial, json!({"op":"gallery"})).await;
    studio_call(&kernel, &mut serial, "workbench",
        json!({"op":"open","value":{"target":"image","path":"#4","filters":{}}})).await;
    let image = studio_view(&kernel, &addr, |state| state["live_state"]["image"]["ref"] == "#4").await;
    assert_eq!(image["live_state"]["image"]["precision"], "Veryfast");
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"switch","value":"pier"})).await;
    let unsupported = studio_view(&kernel, &addr, |state| state["live_state"]["workbench"]["recipe_id"] == "pier"
        && state["live_state"]["detail"]["path"] == "pier").await;
    let workbench = &unsupported["live_state"]["workbench"];
    assert_eq!([&workbench["tier"], &workbench["controls"]["precision_options"]], [&Value::Null, &json!([])]);
    kernel.shutdown().await;

    let overlay = |state: Value| {
        let mut page = real_scale_overlay(canonical_studio_state(state, None, real_scale_hash), &STUDIO_SOURCES, true);
        page["demo_strip"] = canonical_strip(strip.clone());
        page["demo_gallery"] = canonical_gallery(gallery.clone(), &page["recent_media_receipts"]);
        page
    };
    [("fast", fast), ("image", image), ("unsupported", unsupported)].into_iter()
        .map(|(name, state)| (format!("studio_rs_precision_{name}"), overlay(state))).collect()
}

/// A recipe with a draft profile makes a standard image and then two drafts with the adapter of that profile.
/// The overlay applies on top of `studio_rs`.
async fn draft_studio(home: &Path) -> serde_json::Map<String, Value> {
    let (kernel, addr, backend, mut events) = start_scripted_studio(&home.join("data-draft"), home.join("workspace-draft"),
        Scripted { distinct_images: true, real_scale: true, ..Scripted::default() }).await;
    studio_view(&kernel, &addr, |state| state["live_state"]["counts"]["adapters"] == 257).await;
    let mut serial = 0;
    studio_call(&kernel, &mut serial, "save", json!({"target":"recipe","path":"sketch","recipe":{
        "name":"Harbor Sketch","model":REAL_SCALE_MODEL,"prefix":{"positive":"harbor at dusk"},"params":{"aspect":"1:1"},
        "draft":{"steps":8,"cfg":1,"adapter_id":"r12-style.safetensors","adapter_scale":0.8}
    }})).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"switch","value":"sketch"})).await;
    run_studio(&kernel, &addr, &mut events, &mut serial, "sketch-standard", 1).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"tier","value":"draft"})).await;
    run_studio(&kernel, &addr, &mut events, &mut serial, "sketch-draft", 2).await;
    let state = studio_view(&kernel, &addr, |state| {
        let workbench = &state["live_state"]["workbench"];
        state["recent_media_receipts"][0]["attachments"][1]["meta"]["ordinal"] == 3
            && workbench["tier"] == "draft" && workbench["footer_steps"] == 8
    }).await;
    assert_eq!(state["live_state"]["workbench"]["draft_adapter"], "r12-style.safetensors 0.8");
    let sent = json!(*backend.submitted.lock().unwrap());
    assert_eq!(each(&sent, "/steps"), [Value::Null, json!(8), json!(8)]);
    assert_eq!(each(&sent, "/loras/0/scale"), [Value::Null, json!(0.8), json!(0.8)]);
    let strip = studio_query(&kernel, &mut serial, json!({"op":"strip","limit":50})).await;
    assert_eq!(each(&strip["items"], "/provenance/draft"), [json!(true), json!(true), Value::Null]);
    kernel.shutdown().await;
    let mut page = real_scale_overlay(canonical_studio_state(state, None, real_scale_hash), &STUDIO_SOURCES, true);
    page["demo_strip"] = canonical_strip(strip);
    [("studio_rs_draft".into(), page)].into_iter().collect()
}

async fn studio_gallery_pressure(kernel: &SessionKernel, data: &Path, serial: &mut u32) -> (Vec<Value>, Value) {
    {
        let sql = rusqlite::Connection::open(data.join("harness.sqlite")).unwrap();
        sql.execute_batch("
            BEGIN;
            CREATE TEMP TABLE archive AS WITH RECURSIVE n(i) AS (
                SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i<8193
            ) SELECT i, 10000+i AS task, CASE i WHEN 1 THEN 1031 ELSE 2000+i END AS ordinal FROM n;
            INSERT INTO plugin_task SELECT task, 'archive-'||task, 'image-studio', 'archive-'||task,
                'fixture', 'done', 'fixture', '', 2000000000000+i+CASE WHEN i IN (1030,1031) THEN 10000 ELSE 0 END,
                2000000000000+i+CASE WHEN i IN (1030,1031) THEN 10000 ELSE 0 END,
                'studio.generate', '{}', '{}' FROM archive;
            INSERT INTO plugin_task_slot(task,slot_id,status,preview_json,item_json)
                SELECT task,'slot-00','done','{}','{}' FROM archive;
            CREATE TEMP TABLE source AS SELECT b.recipe_hash,b.content_hash,b.mime,b.byte_len,
                m.summary_json,m.meta_json FROM node_blob b JOIN node_blob_meta m USING(node_id,slot)
                WHERE json_extract(m.meta_json,'$.ordinal')=5 LIMIT 1;
            INSERT INTO plugin_task_blob SELECT task,'slot-00',ordinal,recipe_hash,content_hash,mime,byte_len,
                json_set(summary_json,'$.ordinal',ordinal),
                json_set(meta_json,'$.ordinal',ordinal,'$.provenance.recipe_id','archive-'||i,
                    '$.provenance.recipe_name','Archive '||i,'$.result.effective.prompt',
                    CASE i WHEN 1 THEN 'rare harbor marker' WHEN 1030 THEN 'twinned pixels'
                        WHEN 1031 THEN 'twinned pixels' ELSE 'Archive sketch' END)
                FROM archive,source;
            COMMIT;
        ").unwrap();
    }
    let mut pages = Vec::new();
    let mut cursor = Value::Null;
    for _ in 0..8 {
        let page = studio_query(kernel, serial, json!({"op":"gallery","q":"#1,031","cursor":cursor})).await;
        assert_eq!(page["items"], json!([]));
        cursor = page["next_cursor"].clone();
        pages.push(fixture_query(page));
    }
    let tail = studio_query(kernel, serial, json!({"op":"gallery","q":"#1,031","cursor":cursor})).await;
    assert_eq!(tail["items"][0]["key"], "#1031");
    let twins = studio_query(kernel, serial, json!({"op":"gallery","q":"twinned pixels"})).await;
    assert_eq!(each(&twins["items"], "/key"), ["#3031", "#3030"]);
    assert_eq!(twins["items"][0]["hash"], twins["items"][1]["hash"]);
    for (ref_, name) in [("#3031", "Archive 1031"), ("#3030", "Archive 1030")] {
        studio_call(kernel, serial, "workbench", json!({"op":"open","value":{"target":"image","path":ref_}})).await;
        let view = kernel.global_plugin_view_state(STUDIO).await.unwrap();
        assert_eq!(view["live_state"]["image"]["recipe_name"], name);
    }
    let remap = |mut reply: Value| {
        for row in reply["items"].as_array_mut().unwrap() {
            row["hash"] = json!("f4".repeat(32));
        }
        fixture_query(reply)
    };
    pages.push(remap(tail));
    (pages, remap(twins))
}

fn canonical_gallery(mut reply: Value, receipts: &Value) -> Value {
    for row in reply["items"].as_array_mut().unwrap() {
        if let Some(image) = receipts.as_array().unwrap().iter()
            .flat_map(|receipt| receipt["attachments"].as_array().into_iter().flatten())
            .find(|image| image["meta"]["ordinal"] == row["ordinal"])
        {
            row["hash"] = image["blob_hash"].clone();
            row["width"] = image["meta"]["result"]["effective"]["width"].clone();
            row["height"] = image["meta"]["result"]["effective"]["height"].clone();
        }
    }
    fixture_query(reply)
}

fn canonical_strip(mut strip: Value) -> Value {
    for row in strip["items"].as_array_mut().unwrap() {
        if row["pending"] == true { continue; }
        let ordinal = row["ordinal"].clone();
        let hash = real_scale_hash(&json!({"meta":{"ordinal":ordinal,"result":{"effective":{"width":row["width"],"height":row["height"]}}}}));
        row["hash"] = json!(hash);
        row.as_object_mut().unwrap().remove("blob_hash");
        row.as_object_mut().unwrap().remove("created_ms");
        row.as_object_mut().unwrap().remove("date");
    }
    strip.as_object_mut().unwrap().remove("date_groups");
    strip
}

async fn create_pressure(kernel: &SessionKernel, addr: &SessionAddr, serial: &mut u32) -> (Value, Value) {
    let docs = kernel.plugin_documents(STUDIO, None).unwrap();
    let put = |collection: &str, id: &str, mut value: Value| {
        value["schema"] = json!(1);
        value["id"] = json!(id);
        docs.put(collection, id, None, value).unwrap();
    };
    put("subjects", "licia", json!({"name":"Licia de Novus"}));
    put("subjects", "yurii", json!({"name":"Yurii"}));
    for (id, label, file, scale) in [
        ("gown","Gown v2","catalog-000.safetensors",0.8),
        ("rain","Rain FX","catalog-001.safetensors",0.6),
        ("moss","Moss style","catalog-002.safetensors",0.65),
        ("detail","Detail tweaker","catalog-003.safetensors",0.35),
    ] {
        let mut adapter = json!({"label":label,"file":file,"default_scale":scale,"prompt_sets":[],"default_sets":[]});
        if id == "moss" {
            adapter["prompt_sets"] = json!([
                {"id":"triggers","label":"Trigger words","positive":"moss texture"},
                {"id":"style","label":"Illustration style","positive":"illustrated"},
                {"id":"lighting","label":"Soft lighting","positive":"soft light"},
                {"id":"lines","label":"Clean line art","positive":"clean line art"},
                {"id":"color","label":"Earthy colors","positive":"earth tones"}
            ]);
            adapter["default_sets"] = json!(["triggers","style","lighting","lines","color"]);
        }
        put("adapters", id, adapter);
    }
    put("slots", "licia-look", json!({
        "label":"Look","shared":true,"selection":"single","allow_none":false,"default":["gown"],"items":[
            {"id":"gown","label":"Black gown and cane","positive":"black gown and cane","loras":[{"file":"catalog-000.safetensors","scale":0.8}]}
        ]
    }));
    for (id, default, words) in [("licia-outfit", "Uniform", "navy uniform"), ("yurii-outfit", "Yurii’s default", "gray jacket")] {
        put("slots", id, json!({
            "label":"Outfit","shared":true,"selection":"single","allow_none":false,"default":["default"],"items":[
                {"id":"default","label":default,"positive":words},{"id":"casual","label":"Casual","positive":format!("{id} casual")}
            ]
        }));
    }
    put("slots", "passerby", json!({
        "label":"Passerby","shared":true,"selection":"single","allow_none":false,"default":["coat"],"items":[{"id":"coat","label":"Coat","positive":"a passerby in a coat"}]
    }));
    put("blocks", "train", json!({
        "name":"Train station at night","kind":"scene","overlayable":true,"positive":"rain on the platform",
        "slots":[{"slot_id":"passerby"}],"adapters":[{"file":"catalog-001.safetensors","scale":0.6}]
    }));
    put("recipes", "licia-moss", json!({
        "name":"licia-de-novus-yurii-moss-comfy-v2-experimental","model":REAL_SCALE_MODEL,"subject_ids":["licia"],
        "prefix":{"positive":"Licia portrait","loras":[{"file":"catalog-002.safetensors","scale":0.65}]},
        "slots":[{"slot_id":"licia-look","mount_id":"look"},{"slot_id":"licia-outfit","mount_id":"outfit"}]
    }));
    put("recipes", "yurii-moss", json!({
        "name":"moss-comfy","model":"moss-offline","subject_ids":["yurii"],"prefix":{"positive":"Yurii portrait"},
        "slots":[{"slot_id":"yurii-outfit","mount_id":"outfit"}],"params":{"upscale":"missing-upscale-model"}
    }));
    let old_stage = docs.get("workbench", "stage").unwrap().unwrap();
    let stage = json!({"schema":2,"active_recipe_id":"licia-moss","overlays":["train"],"adapter_overrides":{
        "catalog-002.safetensors":{"weights":false,"keep_words":true,"scale":0.6,"from_source":true},
        "catalog-003.safetensors":{"scale":0.35,"standalone":true}
    }});
    let current = docs.put("workbench", "stage", Some(old_stage.rev), stage.clone()).unwrap();
    studio_call(kernel, serial, "workbench", json!({"op":"refresh"})).await;
    let narrow = studio_view(kernel, addr, |state| state["live_state"]["workbench"]["recipe_id"] == "licia-moss"
        && state["live_state"]["detail"]["path"] == "licia-moss").await;
    let workbench = &narrow["live_state"]["workbench"];
    assert_eq!(workbench["adapter_rows"].as_array().unwrap().iter().filter(|row| row["row_kind"] == "controls").count(), 4);
    assert!(workbench.to_string().len() < 24 * 1024);
    let mut stage = stage;
    stage["picks"] = json!({"outfit":["casual"]});
    stage["run_positive"] = json!("On a platform at night, with a long reflection running along the rails and through the station's windows.");
    docs.put("workbench", "stage", Some(current.rev), stage).unwrap();
    studio_call(kernel, serial, "workbench", json!({"op":"edit_field","target":"block","id":"train","field":"show_in_create","value":false})).await;
    studio_call(kernel, serial, "workbench", json!({"op":"switch","value":"yurii-moss"})).await;
    let blocked = studio_view(kernel, addr, |state| state["live_state"]["workbench"]["recipe_id"] == "yurii-moss"
        && state["live_state"]["detail"]["path"] == "yurii-moss").await;
    let workbench = &blocked["live_state"]["workbench"];
    assert_eq!(workbench["ready"], false);
    assert_eq!(workbench["kept_byte_len"], 90);
    assert_eq!(workbench["cut_notice"], "MOSS-Image reads the first 512 tokens. 1 source is cut.");
    assert_eq!(workbench["upscale_missing"], true);
    assert_eq!(workbench["part_rows"][0]["status"], "Hidden");
    assert!(workbench["rows"].as_array().unwrap().iter().any(|row|
        row["key"] == "outfit" && row["selected_label"] == "Yurii’s default" && row["note"]["text"].as_str().unwrap().contains("Casual")));
    (narrow, blocked)
}

fn real_scale_overlay(mut state: Value, sources: &[&str], media: bool) -> Value {
    let mut overlay = json!({});
    if !sources.is_empty() {
        let present: Vec<_> = sources.iter().filter(|source| !state["live_state"][**source].is_null()).collect();
        overlay["live_state"] = Value::Object(present.into_iter()
            .map(|source| (source.to_string(), std::mem::take(&mut state["live_state"][*source]))).collect());
    }
    if media {
        overlay["recent_media_receipts"] = std::mem::take(&mut state["recent_media_receipts"]);
    }
    overlay
}

fn studio_overlay(state: Value, hash: Option<&str>, sources: &[&str], media: bool) -> Value {
    let mut state = canonical_studio_state(state, hash, demo_color);
    let mut overlay = json!({});
    if !sources.is_empty() {
        overlay["live_state"] = Value::Object(sources.iter().map(|source|
            (source.to_string(), std::mem::take(&mut state["live_state"][source]))).collect());
    }
    if media {
        overlay["recent_media_receipts"] = std::mem::take(&mut state["recent_media_receipts"]);
    }
    overlay
}

fn demo_color(image: &Value) -> String {
    let ordinal = image["meta"]["ordinal"].as_u64().unwrap_or(0);
    ["a0", "b2", "c3", "d4", "e5"][(ordinal.saturating_sub(1) as usize) % 5].repeat(32)
}

fn canonical_studio_state(mut state: Value, hash: Option<&str>, image_hash: fn(&Value) -> String) -> Value {
    // Keep live output and data shapes. Only substitute volatile IDs and timestamps
    // and the image bytes the visual fixture supplies through its resource loader.
    state["rev"] = json!(1);
    state["recent_ui_calls"] = json!([]);
    state["recent_receipts"] = json!([]);
    state["active_tasks"] = json!([]);
    let mut serialized = state.to_string();
    for image in state["recent_media_receipts"].as_array().into_iter().flatten()
        .flat_map(|row| row["attachments"].as_array().into_iter().flatten()) {
        if let (Some(blob), Some(_)) = (image["blob_hash"].as_str(), image["meta"]["ordinal"].as_u64()) {
            serialized = serialized.replace(blob, &image_hash(image));
        }
    }
    if let Some(hash) = hash {
        serialized = serialized.replace(hash, &"a0".repeat(32));
    }
    let mut state: Value = serde_json::from_str(&serialized).unwrap();
    fn demo_attachment_sizes(value: &mut Value) {
        match value {
            Value::Object(fields) if fields.contains_key("blob_hash") && fields.contains_key("width") => {
                let dims = match fields["blob_hash"].as_str().and_then(|hash| hash.get(..2)) {
                    Some("a0") => [896, 1152], Some("b2") => [1080, 1920], Some("c3") => [1600, 1600],
                    Some("d4") => [3840, 1080], Some("e5") => [1280, 720], Some("e0") => [768, 1024],
                    Some(prefix) if prefix.starts_with('f') => [1024, 1024], _ => return,
                };
                fields.insert("width".into(), json!(dims[0]));
                fields.insert("height".into(), json!(dims[1]));
            }
            Value::Object(fields) => fields.values_mut().for_each(demo_attachment_sizes),
            Value::Array(items) => items.iter_mut().for_each(demo_attachment_sizes),
            _ => {}
        }
    }
    demo_attachment_sizes(&mut state);
    if let Some(media) = state["recent_media_receipts"].as_array_mut() {
        for (index, receipt) in media.iter_mut().enumerate() {
            // A run keeps one ID across captures: the first ordinal it produced, or its place for an emptied run.
            let call = receipt["attachments"][0]["meta"]["ordinal"].as_i64().map_or(100 - index as i64, |n| 1000 + n);
            receipt["call_node_id"] = json!(call);
            receipt["created_ms"] = json!(call);
            receipt["session_uid"] = json!("studio-fixture");
            receipt["summary"]["result_node_id"] = json!(call + 1000);
            receipt["summary"]["session_title"] = json!("Studio session");
            for attachment in receipt["attachments"].as_array_mut().into_iter().flatten() {
                attachment["call_node_id"] = json!(call);
            }
        }
    }
    if state["live_state"]["image"].is_object() {
        let image = &mut state["live_state"]["image"];
        if let (Some(w), Some(h)) = (image["width"].as_u64(), image["height"].as_u64()) {
            image["size_text"] = json!(format!("{w} × {h}"));
            for row in image["stage"].as_array_mut().into_iter().flatten() {
                row["width"] = json!(w);
                row["height"] = json!(h);
            }
        }
        image["receipt"] = json!({"call_node_id":100,"session_uid":"studio-fixture","branch_id":"main"});
        if image.get("call_node_id").is_some() { image["call_node_id"] = json!(100); }
        if image.get("session_uid").is_some() { image["session_uid"] = json!("studio-fixture"); }
        if image.get("branch_id").is_some() { image["branch_id"] = json!("main"); }
        if image.get("session_title").is_some() { image["session_title"] = json!("Studio session"); }
    }
    state
}

#[test]
fn image_studio_worker_passes_the_domain_contract_in_quickjs() {
    let runtime = rquickjs::Runtime::new().unwrap();
    let context = rquickjs::Context::full(&runtime).unwrap();
    context.with(|ctx| {
        let setup = r#"
            const host = {}, exports = {}, reportsOut = []
            const print = line => reportsOut.push(line)
            Math.random = (() => {
                let seed = 97
                return () => (seed = Math.imul(1664525, seed) + 1013904223 >>> 0) / 4294967296
            })()
        "#;
        let worker: String = studio_modules()
            .into_iter()
            .map(|(_, body)| body)
            .collect::<Vec<_>>()
            .join("\n");
        let tests = include_str!("../../../plugins/image-studio/worker.test.js");
        let result = ctx.eval::<(), _>(format!("{setup}\n{worker}\n{tests}"));
        let reports = ctx.eval::<String, _>("reportsOut.join('\\n')").unwrap();
        assert!(result.is_ok(), "{reports}\n{result:?}");
        assert!(!reports.contains("not ok"), "{reports}");
    });
}

const BRIDGE_MANIFEST: &str = r#"
id = "bridge"
version = "1"
entry = "worker.js"
[capabilities]
slots = ["page"]
tasks = ["vf.image"]
tools = [
  { name = "bridge.rpc", class = "read", ui_only = true, description = "Call a fixture method.", parameters = { type = "object" } },
  { name = "bridge.generate", class = "write", costly = true, description = "Generate fixture images.", parameters = { type = "object" } },
]
[capabilities.docs]
user = ["subjects", "recipes"]
[service]
autostart = true
[[view]]
id = "gallery"
title = "Gallery"
data = { recipes = "docs.user.recipes", gallery = "receipts.media" }
[view.spec]
sections = [{ kind = "section", title = "Gallery" }]
"#;

const BRIDGE_WORKER: &str = r#"
let serial = 100
const waiting = new Map()
const send = frame => host.send(JSON.stringify({jsonrpc: "2.0", ...frame}))
exports.service = frame => {
    if (!frame.method) {
        const replyId = waiting.get(frame.id)
        waiting.delete(frame.id)
        send({id: replyId, result: {content: JSON.stringify(frame.error ?? frame.result)}})
        return
    }
    if (frame.method === "service.init" || frame.method === "service.ping") {
        send({id: frame.id, result: {ok: true}})
        return
    }
    if (frame.method === "service.shutdown") {
        send({id: frame.id, result: {ok: true}})
        return
    }
    const {name, args} = frame.params
    if (name === "bridge.rpc") {
        const id = serial++
        waiting.set(id, frame.id)
        send({id, method: args.method, params: args.params})
    } else if (name === "bridge.generate") {
        const items = Array.from({length: args.count}, (_, cell) => ({
            label: "Cell " + (cell + 1),
            request: args.input_blob ? {operation: "upscale"} : {prompt: "fixture"},
            input_blob: args.input_blob,
            provenance: {cell}
        }))
        send({id: frame.id, result: {content: "started", backend_task: {
            service: "vf.image", idempotency_key: args.key, endpoint_path: "/vf/v1/image-jobs",
            items, summary_header: "Fixture recipe"
        }}})
    }
}
"#;

async fn host_request(app: &axum::Router, method: &str, uri: &str, body: Value) -> (StatusCode, Value) {
    let response = route(app.clone(), Request::builder().method(method).uri(uri)
        .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await;
    let status = response.status();
    let body = to_bytes(response.into_body(), 8 * 1024 * 1024).await.unwrap();
    (status, if body.is_empty() { Value::Null } else { serde_json::from_slice(&body).unwrap() })
}

const BUILTIN_STUDIO_VIEW: &str = "/v1/plugins/image-studio/view-state";

async fn builtin_studio_settings(app: &axum::Router) -> Value {
    let (status, settings) = host_request(app, "GET", "/v1/settings", Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{settings}");
    let plugins = settings["global_plugins"].as_array().unwrap();
    assert_eq!(plugins.len(), 1, "{plugins:?}");
    assert_eq!(plugins[0]["plugin_id"], STUDIO);
    assert_eq!(plugins[0]["origin"], "user_global");
    plugins[0].clone()
}

async fn assert_builtin_studio_running(app: &axum::Router, registry: &Registry) {
    use vf_harness::ext::services::ServiceHealth;
    assert_eq!(host_request(app, "GET", BUILTIN_STUDIO_VIEW, Value::Null).await.0, StatusCode::OK);
    let mut health = registry.global_service_health(STUDIO).unwrap();
    {
        let state = health.wait_for(|state| matches!(state,
            ServiceHealth::Running { .. } | ServiceHealth::Backoff { .. } | ServiceHealth::Quarantined { .. }
        )).await.unwrap();
        assert!(matches!(*state, ServiceHealth::Running { .. }), "{state:?}");
    }
    let (status, state) = host_request(app, "GET", BUILTIN_STUDIO_VIEW, Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{state}");
    assert_eq!(state["service_health"]["state"], "running", "{state}");
}

#[tokio::test]
async fn builtin_image_studio_loads_and_respects_installation_precedence() {
    use std::fs;
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    const CHILD: &str = "VF_TEST_BUILTIN_STUDIO";
    let Some(root) = std::env::var_os(CHILD).map(PathBuf::from) else {
        for with_home in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            command.args(["--exact", "builtin_image_studio_loads_and_respects_installation_precedence", "--nocapture"])
                .env(CHILD, dir.path()).env_remove("HOME").env_remove("VESPERFORGE_HOME");
            if with_home {
                let home = dir.path().join("home");
                fs::create_dir(&home).unwrap();
                command.env("VESPERFORGE_HOME", home);
            }
            let output = command.output().unwrap();
            assert_child_passed(&output);
        }
        return;
    };
    let root = root.canonicalize().unwrap();
    let home = std::env::var_os("VESPERFORGE_HOME").map(PathBuf::from);
    let data = root.join("data");
    let start = || {
        fs::create_dir_all(&data).unwrap();
        let trust = Arc::new(TrustStore::json_file(data.join("plugin-trust.json")).unwrap());
        let host = PluginHost::for_workspaces(trust).with_js_worker(env!("CARGO_BIN_EXE_vesperforge-harness"));
        let registry = Arc::new(Registry::new(builtin::core_contributions(PermissionMode::FullAccess)));
        let kernel = SessionKernel::start_with_plugin_host(KernelConfig {
            data_dir: data.clone(), model: Arc::new(Scripted::default()), registry: registry.clone(),
            streams: None, log_poll: None,
        }, Arc::new(host)).unwrap();
        kernel.enable_builtin_plugins();
        let app = vf_harness::front::web::router(kernel.clone());
        (kernel, app, registry)
    };
    let (kernel, app, registry) = start();
    assert!(kernel.list_sessions(&Default::default()).unwrap().sessions.is_empty());
    let builtin = builtin_studio_settings(&app).await;
    assert_eq!(builtin["enabled"], true, "{builtin}");
    let hash = builtin["content_hash"].as_str().unwrap();
    assert!(hash.len() == 64 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()));
    assert_builtin_studio_running(&app, &registry).await;

    let dir = data.join("builtin-plugins/image-studio");
    let worker = dir.join("src/01_core.js");
    let stamp = |path: &Path| {
        let meta = fs::metadata(path).unwrap();
        assert_eq!(meta.permissions().mode() & 0o777, 0o600);
        (meta.ino(), meta.modified().unwrap())
    };
    let manifest_stamp = stamp(&dir.join("plugin.toml"));
    let worker_stamp = stamp(&worker);
    let mut health = registry.global_service_health(STUDIO).unwrap();
    drop(health.borrow_and_update());
    for _ in 0..2 {
        assert_eq!(builtin_studio_settings(&app).await["content_hash"], hash);
    }
    assert_eq!(stamp(&dir.join("plugin.toml")), manifest_stamp);
    assert_eq!(stamp(&worker), worker_stamp);
    assert!(!health.has_changed().unwrap(), "settings restarted the built-in service");
    assert_eq!(host_request(&app, "POST", "/v1/settings", json!({"plugin_id":STUDIO,"enabled":false})).await.0,
        StatusCode::NO_CONTENT);
    assert_eq!(host_request(&app, "GET", BUILTIN_STUDIO_VIEW, Value::Null).await.0, StatusCode::NOT_FOUND);
    kernel.shutdown().await;
    drop((app, kernel, registry));

    let stale = fs::File::open(&worker).unwrap();
    fs::write(&worker, "old release").unwrap();
    let (kernel, app, registry) = start();
    kernel.ensure_global_plugins().await.unwrap();
    assert_eq!(builtin_studio_settings(&app).await["enabled"], false);
    assert_ne!(stamp(&worker).0, stale.metadata().unwrap().ino(), "replacement must be atomic");
    assert_eq!(fs::read_to_string(&worker).unwrap(), include_str!("../../../plugins/image-studio/src/01_core.js"));
    assert_eq!(host_request(&app, "POST", "/v1/settings", json!({"plugin_id":STUDIO,"enabled":true})).await.0,
        StatusCode::NO_CONTENT);
    assert_builtin_studio_running(&app, &registry).await;
    assert_eq!(host_request(&app, "POST", "/v1/plugins/image-studio/reload", Value::Null).await.0, StatusCode::OK);
    assert_builtin_studio_running(&app, &registry).await;

    if let Some(home) = home {
        assert!(!home.join("plugins").exists());
        let user = home.join("plugins/image-studio");
        write_studio_plugin(&user, "");
        let script = format!("// local version\n{}", fs::read_to_string(&worker).unwrap());
        fs::write(user.join("src/01_core.js"), &script).unwrap();
        let user_plugin = builtin_studio_settings(&app).await;
        assert_ne!(user_plugin["content_hash"], hash);
        assert_builtin_studio_running(&app, &registry).await;
        assert_eq!(fs::read_to_string(user.join("src/01_core.js")).unwrap(), script);
        fs::copy(&worker, user.join("src/01_core.js")).unwrap();
        assert_eq!(builtin_studio_settings(&app).await["content_hash"], hash);
        assert_builtin_studio_running(&app, &registry).await;
        fs::remove_dir_all(&user).unwrap();
        assert_eq!(builtin_studio_settings(&app).await["content_hash"], hash);
        assert_builtin_studio_running(&app, &registry).await;
    }
    let workspace = root.join("workspace");
    let shadow_dir = workspace.join(".vf/plugins/image-studio");
    fs::create_dir_all(&shadow_dir).unwrap();
    fs::write(shadow_dir.join("plugin.toml"), "id = \"image-studio\"\nversion = \"1\"\n").unwrap();
    let addr = kernel.open(workspace, HostInjection::default()).await.unwrap();
    kernel.refresh_workspace_plugins(&addr).await.unwrap();
    let shadow = kernel.snapshot(&addr).unwrap().plugins.into_iter().find(|plugin| plugin["plugin_id"] == STUDIO).unwrap();
    assert_eq!(shadow["id_conflict"], true);
    assert_eq!(shadow["disabled"], true);
    assert_eq!(shadow["diagnostic"]["pointer"], "/id");
    kernel.shutdown().await;
}

async fn bridge_rpc(app: &axum::Router, method: &str, params: Value) -> Value {
    let (status, reply) = host_request(app, "POST", "/v1/plugins/bridge/ui-call",
        json!({"tool":"bridge.rpc","op_id":"","args":{"method":method,"params":params}})).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["is_error"], false, "{reply}");
    serde_json::from_str(reply["content"].as_str().unwrap()).unwrap()
}

#[tokio::test(start_paused = true)]
async fn worker_receipt_queries_and_attachment_deletes_are_scoped() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let data = root.join("data");
    std::fs::create_dir(&data).unwrap();
    let trust = Arc::new(TrustStore::json_file(data.join("plugin-trust.json")).unwrap());
    let workspace = root.join("workspace");
    let other_workspace = root.join("other-workspace");
    let manifest = BRIDGE_MANIFEST.replace("user = [\"subjects\", \"recipes\"]", "workspace = [\"recipes\"]")
        .replace("docs.user.recipes", "docs.workspace.recipes");
    for (workspace, id) in [(&workspace, "bridge"), (&workspace, "other"), (&other_workspace, "bridge")] {
        let path = PathBuf::from(".vf/plugins").join(id);
        let target = workspace.join(&path);
        std::fs::create_dir_all(&target).unwrap();
        std::fs::write(target.join("plugin.toml"), manifest.replace("bridge", id)).unwrap();
        std::fs::write(target.join("worker.js"), BRIDGE_WORKER.replace("bridge", id)).unwrap();
        let preview = PluginPreview::read(workspace, &path).unwrap();
        trust.grant(workspace, id, &preview.content_hash).unwrap();
    }
    let host = PluginHost::for_workspaces(trust).with_js_worker(env!("CARGO_BIN_EXE_vesperforge-harness"));
    let kernel = SessionKernel::start_with_plugin_host(KernelConfig {
        data_dir: data.clone(), model: Arc::new(Scripted { distinct_images: true, ..Default::default() }), streams: None, log_poll: None,
        registry: Arc::new(Registry::new(builtin::core_contributions(PermissionMode::FullAccess))),
    }, Arc::new(host)).unwrap();
    let addr = kernel.open(workspace.clone(), HostInjection::default()).await.unwrap();
    let other_addr = kernel.open(other_workspace, HostInjection::default()).await.unwrap();
    let app = vf_harness::front::web::router(kernel.clone());

    let (clock, held) = std::sync::mpsc::channel::<()>();
    let clock_guard = tokio::task::spawn_blocking(move || held.recv());
    let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();
    for (key, count) in [("first", 2), ("second", 1)] {
        kernel.dispatch(KernelCommand::RunPluginTool {
            addr: addr.clone(), op: OpId(key.into()), plugin: "bridge".into(), tool: "bridge.generate".into(),
            args: json!({"key":key,"count":count}), summary: "Generate fixture image".into(),
        }).await.unwrap();
        next_done(&mut events).await;
    }

    let call = |session: &str, plugin: &str, method: &str, params: Value| {
        let uri = format!("/v1/sessions/{session}/plugins/{plugin}/ui-call");
        let args = json!({"tool":format!("{plugin}.rpc"),"op_id":"","args":{"method":method,"params":params}});
        let app = &app;
        async move {
            let (status, reply) = host_request(app, "POST", &uri, args).await;
            assert_eq!(status, StatusCode::OK, "{reply}");
            assert_eq!(reply["is_error"], false, "{reply}");
            serde_json::from_str::<Value>(reply["content"].as_str().unwrap()).unwrap()
        }
    };
    let own = |method, params| call(&addr.session, "bridge", method, params);

    let first = own("receipts.list", json!({"with_attachments":true,"limit":1})).await;
    assert_eq!(first["receipts"].as_array().unwrap().len(), 1);
    let newest = &first["receipts"][0];
    assert_eq!(newest["attachments"][0]["meta"]["ordinal"], 3);
    let next = own("receipts.list", json!({
        "with_attachments": true, "limit": 1, "before_ms": newest["created_ms"], "before_node_id": newest["call_node_id"],
    })).await;
    assert_eq!(next["receipts"].as_array().unwrap().len(), 1);
    let oldest = &next["receipts"][0];
    assert_eq!(oldest["attachments"][0]["meta"]["ordinal"], 1);
    let hash = newest["attachments"][0]["blob_hash"].as_str().unwrap();

    for (selector, receipt) in [(json!({"ordinal":1}), oldest), (json!({"blob_hash":hash}), newest)] {
        let found = own("receipts.lookup", selector).await;
        assert_eq!(found, json!({
            "found": true, "receipt": receipt, "attachment": receipt["attachments"][0],
            "meta": receipt["attachments"][0]["meta"],
        }));
    }
    let kept_hash = oldest["attachments"][0]["blob_hash"].as_str().unwrap();
    assert_eq!(own("blobs.pin", json!({"blob_hash":kept_hash,"pinned":true})).await["pinned"], true);
    let pinned = own("receipts.lookup", json!({"ordinal":1})).await;
    assert_eq!(pinned["attachment"]["pinned"], true);
    assert_eq!(pinned["meta"], oldest["attachments"][0]["meta"]);
    let kept = own("receipts.list", json!({"pinned_only":true})).await;
    assert_eq!(kept["receipts"].as_array().unwrap().len(), 1);
    assert_eq!(kept["receipts"][0]["attachments"], json!([pinned["attachment"]]));

    let remove = |selectors| own("receipts.delete_attachments", json!({"selectors":selectors}));
    let rejected = remove(json!([{"ordinal":2},{"ordinal":1}])).await;
    assert_eq!(rejected["message"], "kept images cannot be deleted; unkeep them first");
    assert_eq!(own("receipts.lookup", json!({"ordinal":2})).await["found"], true);
    for selectors in [json!([]), json!(vec![json!({"ordinal":2}); 65]), json!([{"ordinal":2,"blob_hash":hash}])] {
        assert_eq!(remove(selectors).await["code"], -32602);
    }
    let missing = remove(json!([{"ordinal":2},{"ordinal":99}])).await;
    assert_eq!(missing["code"], -32000);
    assert_eq!(own("receipts.lookup", json!({"ordinal":2})).await["found"], true);

    for params in [json!({}), json!({"ordinal":1,"blob_hash":hash})] {
        assert_eq!(own("receipts.lookup", params).await["code"], -32602);
    }
    for (session, plugin) in [(&addr.session, "other"), (&other_addr.session, "bridge")] {
        for mut selector in [json!({"ordinal":1}), json!({"blob_hash":hash})] {
            selector["plugin_id"] = json!("bridge");
            selector["scope_root"] = json!(workspace);
            assert_eq!(call(session, plugin, "receipts.lookup", selector).await, json!({"found":false}));
        }
        assert_eq!(call(session, plugin, "receipts.delete_attachments", json!({
            "selectors":[{"ordinal":1}], "plugin_id":"bridge", "scope_root":workspace,
        })).await["code"], -32000);
        assert_eq!(call(session, plugin, "receipts.list", json!({
            "with_attachments": true, "plugin_id": "bridge", "scope_root": workspace,
        })).await, json!({"receipts":[]}));
    }
    let old_call = oldest["call_node_id"].as_i64().unwrap();
    let new_call = newest["call_node_id"].as_i64().unwrap();
    let old_node = oldest["summary"]["result_node_id"].as_i64().unwrap();
    let new_node = newest["summary"]["result_node_id"].as_i64().unwrap();
    let db = rusqlite::Connection::open(data.join("harness.sqlite")).unwrap();
    // A separate slot holds the same hash as the newest receipt.
    db.execute("INSERT INTO node_blob
        SELECT ?1,'attachment:002',recipe_hash,content_hash,mime,byte_len,audience
        FROM node_blob WHERE node_id=?2 AND slot='attachment:000'", [old_node, new_node]).unwrap();
    let snapshot = |id| kernel.snapshot(&addr).unwrap().nodes.into_iter().find(|node| node.id == id).unwrap();
    let mut before = snapshot(new_node);
    assert_eq!(remove(json!([{"blob_hash":hash},{"ordinal":3}])).await, json!({"deleted":1}));
    assert!(media_patch(&mut events, new_call).await.attachments.is_empty());
    before.blobs.clear();
    assert_eq!(snapshot(new_node), before);
    assert_eq!(own("receipts.lookup", json!({"blob_hash":hash})).await["receipt"]["call_node_id"], old_call);
    assert_eq!(remove(json!([{"ordinal":2},{"blob_hash":hash}])).await, json!({"deleted":2}));
    let refreshed = media_patch(&mut events, old_call).await;
    assert_eq!(refreshed.attachments.len(), 1);
    assert_eq!(refreshed.attachments[0].blob_hash, kept_hash);
    db.execute("UPDATE upload_pin SET expires_ms=0", []).unwrap();
    kernel.blobs().collect_garbage().unwrap();
    assert!(kernel.blobs().get(hash).unwrap().is_none());
    assert!(kernel.blobs().get(kept_hash).unwrap().is_some());
    assert_eq!(db.query_row("SELECT count(*) FROM node_blob_meta", [], |row| row.get::<_, u32>(0)).unwrap(), 1);

    kernel.shutdown().await;
    drop(clock);
    assert!(clock_guard.await.unwrap().is_err());
}

/// Nine images with 256 KiB provenance each. Views and patches read only summaries, a lookup returns
/// one full image, and a full list continues over several pages. Metadata of an older build reads the same.
#[tokio::test(start_paused = true)]
async fn large_image_metadata_stays_out_of_views_and_pages_through_full_lists() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let data = root.join("data");
    std::fs::create_dir(&data).unwrap();
    let trust = Arc::new(TrustStore::json_file(data.join("plugin-trust.json")).unwrap());
    let workspace = root.join("workspace");
    let path = PathBuf::from(".vf/plugins/bridge");
    std::fs::create_dir_all(workspace.join(&path)).unwrap();
    std::fs::write(workspace.join(&path).join("plugin.toml"), BRIDGE_MANIFEST
        .replace("user = [\"subjects\", \"recipes\"]", "workspace = [\"recipes\"]")
        .replace("docs.user.recipes", "docs.workspace.recipes")).unwrap();
    std::fs::write(workspace.join(&path).join("worker.js"), BRIDGE_WORKER.replace(
        "provenance: {cell}", "provenance: {cell, words: \"雪\".repeat(87000)}, display: {cell_label: \"Cell \" + cell}")).unwrap();
    trust.grant(&workspace, "bridge", &PluginPreview::read(&workspace, &path).unwrap().content_hash).unwrap();
    let host = PluginHost::for_workspaces(trust).with_js_worker(env!("CARGO_BIN_EXE_vesperforge-harness"));
    let kernel = SessionKernel::start_with_plugin_host(KernelConfig {
        data_dir: data.clone(), model: Arc::new(Scripted { distinct_images: true, ..Default::default() }), streams: None, log_poll: None,
        registry: Arc::new(Registry::new(builtin::core_contributions(PermissionMode::FullAccess))),
    }, Arc::new(host)).unwrap();
    let app = vf_harness::front::web::router(kernel.clone());
    let (clock, held) = std::sync::mpsc::channel::<()>();
    let clock_guard = tokio::task::spawn_blocking(move || held.recv());
    let addr = kernel.open(workspace, HostInjection::default()).await.unwrap();
    let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();
    for (key, count) in [("first", 8), ("second", 1)] {
        kernel.dispatch(KernelCommand::RunPluginTool {
            addr: addr.clone(), op: OpId(key.into()), plugin: "bridge".into(), tool: "bridge.generate".into(),
            args: json!({"key":key,"count":count}), summary: "Generate fixture image".into(),
        }).await.unwrap();
        next_done(&mut events).await;
    }
    let base = format!("/v1/sessions/{}/plugins/bridge", addr.session);
    let rpc = |method: &str, params: Value| {
        let args = json!({"tool":"bridge.rpc","op_id":"","args":{"method":method,"params":params}});
        let (app, uri) = (&app, format!("{base}/ui-call"));
        async move {
            let (status, reply) = host_request(app, "POST", &uri, args).await;
            assert_eq!(status, StatusCode::OK, "{reply}");
            assert_eq!(reply["is_error"], false, "{reply}");
            serde_json::from_str::<Value>(reply["content"].as_str().unwrap()).unwrap()
        }
    };
    let words = json!("雪".repeat(87000));
    let images = |receipts: &Value| receipts.as_array().unwrap().iter()
        .flat_map(|receipt| receipt["attachments"].as_array().unwrap().clone()).collect::<Vec<_>>();
    let ordinals = |images: &[Value]| images.iter().map(|image| image["meta"]["ordinal"].as_u64().unwrap()).collect::<Vec<_>>();
    let order = [9, 1, 2, 3, 4, 5, 6, 7, 8];
    let db = rusqlite::Connection::open(data.join("harness.sqlite")).unwrap();

    // Unreadable full metadata proves that no list touches it.
    db.execute_batch("CREATE TEMP TABLE kept AS SELECT node_id,slot,meta_json FROM node_blob_meta;
        UPDATE node_blob_meta SET meta_json='unreadable'").unwrap();
    let (_, view) = host_request(&app, "GET", &format!("{base}/view-state"), Value::Null).await;
    let (_, list) = host_request(&app, "GET", &format!("{base}/receipts?limit=64"), Value::Null).await;
    let page = rpc("receipts.list", json!({"with_attachments":true,"summary":true})).await;
    for receipts in [&view["recent_receipts"], &view["recent_media_receipts"], &list, &page["receipts"]] {
        let shown = images(receipts);
        assert_eq!(ordinals(&shown), order);
        for image in shown {
            assert!(image.to_string().len() < 1024, "{image}");
            assert!(image["meta"]["provenance"]["cell_label"].is_string());
            assert!(image["meta"]["provenance"].get("words").is_none());
        }
    }
    db.execute_batch("UPDATE node_blob_meta SET meta_json=
        (SELECT meta_json FROM kept k WHERE k.node_id=node_blob_meta.node_id AND k.slot=node_blob_meta.slot)").unwrap();

    for older in [false, true] {
        if older {
            db.execute_batch("UPDATE node SET meta_json=json_set(meta_json,'$.attachment_meta',(
                    SELECT json_group_object(slot,json(meta_json)) FROM node_blob_meta s WHERE s.node_id=node.id))
                WHERE id IN (SELECT node_id FROM node_blob_meta);
                DELETE FROM node_blob_meta").unwrap();
            let page = rpc("receipts.list", json!({"with_attachments":true,"summary":true})).await;
            let shown = images(&page["receipts"]);
            assert_eq!(ordinals(&shown), order);
            assert!(shown.iter().all(|image| image["meta"].to_string().len() <= 1024));
        }
        let found = rpc("receipts.lookup", json!({"ordinal":3})).await;
        assert_eq!(found["meta"]["provenance"], json!({"cell":2,"words":words}));
        assert_eq!(found["attachment"]["meta"], found["meta"]);
        assert!(images(&json!([found["receipt"]])).iter().all(|image| image["meta"].to_string().len() <= 1024));

        let mut all = Vec::new();
        let mut query = json!({"with_attachments":true,"limit":64});
        let mut pages = 0;
        loop {
            let page = rpc("receipts.list", query.clone()).await;
            assert!(page.to_string().len() < 3 * 1024 * 1024);
            all.extend(images(&page["receipts"]));
            pages += 1;
            let Some(next) = page.get("next").and_then(Value::as_object) else { break };
            query.as_object_mut().unwrap().extend(next.clone());
        }
        assert_eq!(pages, 2, "{older}");
        assert_eq!(ordinals(&all), order, "{older}");
        assert!(all.iter().all(|image| image["meta"]["provenance"]["words"] == words), "{older}");
    }

    kernel.shutdown().await;
    drop(clock);
    assert!(clock_guard.await.unwrap().is_err());
}

/// Three images share one content hash. The oldest keeps the metadata of an older build, which is found by
/// that hash. The newer slots have rows of their own without an ordinal, so ordinal 1 never selects them.
/// Pages also count attachments without metadata.
#[tokio::test(start_paused = true)]
async fn ordinals_of_an_older_build_never_select_a_newer_slot_with_the_same_hash() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let data = root.join("data");
    std::fs::create_dir(&data).unwrap();
    let trust = Arc::new(TrustStore::json_file(data.join("plugin-trust.json")).unwrap());
    let workspace = root.join("workspace");
    let path = PathBuf::from(".vf/plugins/bridge");
    std::fs::create_dir_all(workspace.join(&path)).unwrap();
    std::fs::write(workspace.join(&path).join("plugin.toml"), BRIDGE_MANIFEST
        .replace("user = [\"subjects\", \"recipes\"]", "workspace = [\"recipes\"]")
        .replace("docs.user.recipes", "docs.workspace.recipes")).unwrap();
    std::fs::write(workspace.join(&path).join("worker.js"), BRIDGE_WORKER).unwrap();
    trust.grant(&workspace, "bridge", &PluginPreview::read(&workspace, &path).unwrap().content_hash).unwrap();
    let host = PluginHost::for_workspaces(trust).with_js_worker(env!("CARGO_BIN_EXE_vesperforge-harness"));
    let kernel = SessionKernel::start_with_plugin_host(KernelConfig {
        data_dir: data.clone(), model: Arc::new(Scripted::default()), streams: None, log_poll: None,
        registry: Arc::new(Registry::new(builtin::core_contributions(PermissionMode::FullAccess))),
    }, Arc::new(host)).unwrap();
    let app = vf_harness::front::web::router(kernel.clone());
    let (clock, held) = std::sync::mpsc::channel::<()>();
    let clock_guard = tokio::task::spawn_blocking(move || held.recv());
    let addr = kernel.open(workspace, HostInjection::default()).await.unwrap();
    let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();
    for key in ["first", "second", "third"] {
        kernel.dispatch(KernelCommand::RunPluginTool {
            addr: addr.clone(), op: OpId(key.into()), plugin: "bridge".into(), tool: "bridge.generate".into(),
            args: json!({"key":key,"count":1}), summary: "Generate fixture image".into(),
        }).await.unwrap();
        next_done(&mut events).await;
    }
    let uri = format!("/v1/sessions/{}/plugins/bridge/ui-call", addr.session);
    let rpc = |method: &str, params: Value| {
        let args = json!({"tool":"bridge.rpc","op_id":"","args":{"method":method,"params":params}});
        let (app, uri) = (&app, &uri);
        async move {
            let (status, reply) = host_request(app, "POST", uri, args).await;
            assert_eq!(status, StatusCode::OK, "{reply}");
            serde_json::from_str::<Value>(reply["content"].as_str().unwrap()).unwrap()
        }
    };
    let list = rpc("receipts.list", json!({"with_attachments":true})).await;
    let [third, second, first] = [0, 1, 2].map(|index| (
        list["receipts"][index]["call_node_id"].clone(), list["receipts"][index]["summary"]["result_node_id"].as_i64().unwrap()));
    assert_eq!(list["receipts"][0]["attachments"][0]["blob_hash"], list["receipts"][2]["attachments"][0]["blob_hash"]);

    let db = rusqlite::Connection::open(data.join("harness.sqlite")).unwrap();
    db.execute("INSERT INTO blob_meta SELECT b.content_hash,s.meta_json FROM node_blob b
        JOIN node_blob_meta s USING (node_id,slot) WHERE b.node_id=?1", [first.1]).unwrap();
    db.execute("DELETE FROM node_blob_meta WHERE node_id=?1", [first.1]).unwrap();
    db.execute("UPDATE node SET meta_json=json_remove(meta_json,'$.attachment_meta') WHERE id IN (?1,?2,?3)",
        [first.1, second.1, third.1]).unwrap();
    db.execute("UPDATE node_blob_meta SET meta_json='{\"note\":1}',summary_json='{\"note\":1}' WHERE node_id=?1", [second.1]).unwrap();
    db.execute("UPDATE node_blob_meta SET meta_json='null',summary_json='null' WHERE node_id=?1", [third.1]).unwrap();

    let list = rpc("receipts.list", json!({"with_attachments":true,"summary":true})).await;
    let metas = [0, 1, 2].map(|index| list["receipts"][index]["attachments"][0]["meta"].clone());
    assert_eq!((&metas[0], &metas[1], &metas[2]["ordinal"]), (&Value::Null, &json!({"note":1}), &json!(1)));
    let found = rpc("receipts.lookup", json!({"ordinal":1})).await;
    assert_eq!((&found["receipt"]["call_node_id"], &found["meta"]["ordinal"]), (&first.0, &json!(1)));
    assert_eq!(rpc("receipts.delete_attachments", json!({"selectors":[{"ordinal":1}]})).await, json!({"deleted":1}));
    let left = rpc("receipts.list", json!({"with_attachments":true})).await;
    let calls: Vec<_> = left["receipts"].as_array().unwrap().iter().map(|receipt| receipt["call_node_id"].clone()).collect();
    assert_eq!(calls, [third.0, second.0]);
    assert_eq!(rpc("receipts.lookup", json!({"ordinal":1})).await, json!({"found":false}));

    db.execute("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i<20000)
        INSERT INTO node_blob SELECT node_id,printf('attachment:%05d',i),recipe_hash,content_hash,'image/png',byte_len,audience
        FROM node_blob,n WHERE node_id=?1", [second.1]).unwrap();
    db.execute("DELETE FROM blob_meta", []).unwrap();
    for summary in [false, true] {
        let mut query = json!({"with_attachments":true,"limit":64,"summary":summary});
        let (mut pages, mut total) = (0, 0);
        loop {
            let page = rpc("receipts.list", query.clone()).await;
            assert!(page.to_string().len() <= 2 * 1024 * 1024 + 1024, "{summary}");
            total += page["receipts"].as_array().unwrap().iter()
                .map(|receipt| receipt["attachments"].as_array().unwrap().len()).sum::<usize>();
            pages += 1;
            let Some(next) = page.get("next").and_then(Value::as_object) else { break };
            query.as_object_mut().unwrap().extend(next.clone());
        }
        assert!(pages > 1, "{summary}");
        assert_eq!(total, 20_002, "{summary}");
    }

    kernel.shutdown().await;
    drop(clock);
    assert!(clock_guard.await.unwrap().is_err());
}

/// A tool call carries the session that runs it. A worker that passes that session on sees only that
/// session's receipts. A lookup by ordinal without a session still finds any receipt of the plugin.
#[tokio::test(start_paused = true)]
async fn worker_receipt_queries_stay_in_the_calling_session() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let data = root.join("data");
    std::fs::create_dir(&data).unwrap();
    let trust = Arc::new(TrustStore::json_file(data.join("plugin-trust.json")).unwrap());
    let workspace = root.join("workspace");
    let path = PathBuf::from(".vf/plugins/bridge");
    std::fs::create_dir_all(workspace.join(&path)).unwrap();
    std::fs::write(workspace.join(&path).join("plugin.toml"), BRIDGE_MANIFEST
        .replace("user = [\"subjects\", \"recipes\"]", "workspace = [\"recipes\"]")
        .replace("docs.user.recipes", "docs.workspace.recipes")).unwrap();
    std::fs::write(workspace.join(&path).join("worker.js"), BRIDGE_WORKER
        .replace("provenance: {cell}", "provenance: {cell, caller: frame.params.session_uid ?? null}")).unwrap();
    trust.grant(&workspace, "bridge", &PluginPreview::read(&workspace, &path).unwrap().content_hash).unwrap();
    let host = PluginHost::for_workspaces(trust).with_js_worker(env!("CARGO_BIN_EXE_vesperforge-harness"));
    let kernel = SessionKernel::start_with_plugin_host(KernelConfig {
        data_dir: data, model: Arc::new(Scripted { distinct_images: true, ..Default::default() }), streams: None, log_poll: None,
        registry: Arc::new(Registry::new(builtin::core_contributions(PermissionMode::FullAccess))),
    }, Arc::new(host)).unwrap();
    let app = vf_harness::front::web::router(kernel.clone());
    let (clock, held) = std::sync::mpsc::channel::<()>();
    let clock_guard = tokio::task::spawn_blocking(move || held.recv());
    let mut sessions = Vec::new();
    for key in ["a", "b"] {
        let addr = kernel.open(workspace.clone(), HostInjection::default()).await.unwrap();
        let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();
        kernel.dispatch(KernelCommand::RunPluginTool {
            addr: addr.clone(), op: OpId(key.into()), plugin: "bridge".into(), tool: "bridge.generate".into(),
            args: json!({"key":key,"count":1}), summary: "Generate fixture image".into(),
        }).await.unwrap();
        next_done(&mut events).await;
        sessions.push(addr.session);
    }
    let [a, b] = sessions.as_slice() else { unreachable!() };
    let rpc = |method: &str, params: Value| {
        let args = json!({"tool":"bridge.rpc","op_id":"","args":{"method":method,"params":params}});
        let (app, uri) = (&app, format!("/v1/sessions/{a}/plugins/bridge/ui-call"));
        async move {
            let (status, reply) = host_request(app, "POST", &uri, args).await;
            assert_eq!(status, StatusCode::OK, "{reply}");
            serde_json::from_str::<Value>(reply["content"].as_str().unwrap()).unwrap()
        }
    };

    let all = rpc("receipts.list", json!({"with_attachments":true})).await;
    let owners: Vec<_> = all["receipts"].as_array().unwrap().iter().map(|receipt| (
        receipt["session_uid"].as_str().unwrap().to_owned(),
        receipt["attachments"][0]["meta"]["provenance"]["caller"].clone(),
        receipt["attachments"][0]["meta"]["ordinal"].as_u64().unwrap(),
    )).collect();
    assert_eq!(owners, [(b.clone(), Value::Null, 2), (a.clone(), Value::Null, 1)], "page-initiated RunPluginTool sends session_uid: null while committing to the active session");
    for (session, ordinal) in [(a, 1), (b, 2)] {
        let page = rpc("receipts.list", json!({"with_attachments":true,"session_uid":session})).await;
        let receipts = page["receipts"].as_array().unwrap();
        assert_eq!(receipts.len(), 1, "{session}");
        assert_eq!(receipts[0]["session_uid"], json!(session));
        assert_eq!(receipts[0]["attachments"][0]["meta"]["ordinal"], ordinal);
    }
    let b_hash = all["receipts"][0]["attachments"][0]["blob_hash"].clone();
    for (selector, found) in [
        (json!({"ordinal":2,"session_uid":a}), false),
        (json!({"blob_hash":b_hash,"session_uid":a}), false),
        (json!({"ordinal":1,"session_uid":a}), true),
        (json!({"ordinal":2}), true),
    ] {
        let reply = rpc("receipts.lookup", selector.clone()).await;
        assert_eq!(reply["found"], found, "{selector}");
        if found {
            let owner = if selector["ordinal"] == 1 { a } else { b };
            assert_eq!(reply["receipt"]["session_uid"], json!(owner), "{selector}");
        }
    }
    let refused = rpc("receipts.delete_attachments", json!({"selectors":[{"ordinal":2,"session_uid":a}]})).await;
    assert_eq!(refused["code"], -32000);
    assert_eq!(rpc("receipts.lookup", json!({"ordinal":2})).await["found"], true);

    kernel.shutdown().await;
    drop(clock);
    assert!(clock_guard.await.unwrap().is_err());
}

#[test]
fn project_manifests_cannot_declare_or_link_user_documents_or_bind_settings() {
    use vf_harness::ext::manifest::Manifest;
    assert_eq!(Manifest::parse(BRIDGE_MANIFEST).unwrap_err().pointer, "/capabilities/docs/user");
    let binding = BRIDGE_MANIFEST.replace("user = [\"subjects\", \"recipes\"]", "workspace = [\"recipes\"]");
    assert_eq!(Manifest::parse(&binding).unwrap_err().pointer, "/view/0/data/recipes");
    let key = r#"
id = "example"
version = "1"
[capabilities]
commands = ["command"]
[[command]]
name = "command"
[[keybinding]]
chord = "Mod+,"
command = "command"
"#;
    assert_eq!(Manifest::parse(key).unwrap_err().pointer, "/keybinding/0/chord");
}

async fn direct_result(kernel: &SessionKernel, addr: &SessionAddr, events: &mut vf_harness::kernel::EventStream) {
    loop {
        match events.next().await.unwrap().ev {
            ServerEvent::ApprovalRequested { .. } => panic!("direct tool waited for another approval"),
            ServerEvent::RunState { phase: RunPhase::Done, .. } => break,
            ServerEvent::RunState { phase: RunPhase::Failed | RunPhase::Aborted | RunPhase::Interrupted | RunPhase::Fenced, .. } =>
                panic!("direct tool did not finish"),
            ServerEvent::Error { code, message, .. } => panic!("{code}: {message}"),
            _ => {}
        }
    }
    let last_result = kernel.snapshot(addr).unwrap().nodes.into_iter().rev()
        .find(|node| node.kind == vf_harness_proto::tree::NodeKind::ToolResult).unwrap();
    assert_eq!(last_result.meta.unwrap()["approval_source"], json!({"kind":"approved_once"}));
}

async fn media_patch(events: &mut vf_harness::kernel::EventStream, call_node: i64) -> vf_harness_proto::tree::PluginReceipt {
    tokio::time::advance(Duration::from_millis(50)).await;
    loop {
        if let ServerEvent::PluginViewPatch(patch) = events.next().await.unwrap().ev
            && let Some(receipt) = patch.media_receipts.into_iter().find(|receipt| receipt.call_node_id == call_node)
        {
            assert_eq!(patch.plugin_id, "bridge");
            assert!(patch.receipt_appended.is_empty());
            return receipt;
        }
    }
}

#[tokio::test(start_paused = true)]
async fn global_plugins_open_without_sessions_and_keep_one_service_scope() {
    const CHILD: &str = "VF_TEST_GLOBAL_PLUGIN_HOME";
    let Some(home) = std::env::var_os(CHILD).map(PathBuf::from) else {
        // Set the process-wide home only in this isolated test process.
        let dir = tempfile::tempdir().unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "global_plugins_open_without_sessions_and_keep_one_service_scope", "--nocapture"])
            .env(CHILD, dir.path()).env("VESPERFORGE_HOME", dir.path())
            .output().unwrap();
        assert_child_passed(&output);
        return;
    };
    let (clock, held) = std::sync::mpsc::channel::<()>();
    let clock_guard = tokio::task::spawn_blocking(move || held.recv());

    let install = |id: &str, manifest: &str, entry: &str, script: &str| {
        let path = home.join("plugins").join(id);
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(path.join("plugin.toml"), manifest).unwrap();
        std::fs::write(path.join(entry), script).unwrap();
    };
    let ha_manifest = include_str!("../../../plugins/home-assistant/plugin.toml").replace("autostart = false", "autostart = true");
    let ha_service = format!("Date.now = () => 4102444800000\n{}", include_str!("../../../plugins/home-assistant/service.js"));
    let model = Arc::new(Scripted::default());
    let data = home.join("state/harness");
    let registry = Arc::new(Registry::new(builtin::core_contributions(PermissionMode::SandboxAuto)));
    let kernel = SessionKernel::start_with_permission_mode(KernelConfig {
        data_dir: data.clone(), model: model.clone(), streams: None, log_poll: None,
        registry: registry.clone(),
    }, Some(PermissionMode::SandboxAuto)).unwrap();
    let app = vf_harness::front::web::router(kernel.clone());
    let (status, settings) = host_request(&app, "GET", "/v1/settings", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(settings["global_plugins"], json!([]));
    assert_eq!(settings["host"]["default_permission_mode"], "sandbox-auto");
    assert_eq!(host_request(&app, "POST", "/v1/settings", json!({"plugin_id":"missing","enabled":true})).await.0,
        StatusCode::NOT_FOUND);
    install("bridge", BRIDGE_MANIFEST, "worker.js", BRIDGE_WORKER);
    assert_eq!(host_request(&app, "POST", "/v1/plugins/bridge/reload", Value::Null).await.0, StatusCode::OK);
    assert_eq!(registry.published_global_plugin_ids(), ["bridge"]);
    install(HOME, &ha_manifest, "service.js", &ha_service);
    install("invalid", "id = not TOML", "worker.js", "");
    let (status, settings) = host_request(&app, "GET", "/v1/settings", Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{settings}");
    let plugins = settings["global_plugins"].as_array().unwrap();
    let entry = |id: &str| plugins.iter().find(|entry| entry["plugin_id"] == id).unwrap();
    assert!(entry("bridge")["content_hash"].is_string(), "{}", entry("bridge"));
    assert_eq!(entry(HOME)["origin"], "user_global");
    assert_eq!(entry(HOME)["enabled"], true);
    let hash = entry(HOME)["content_hash"].as_str().unwrap();
    assert_eq!(hash.len(), 64);
    assert_eq!(hash, PluginPreview::read(&home, &home.join("plugins/home-assistant")).unwrap().content_hash);
    assert!(entry("invalid")["content_hash"].is_null());
    assert!(entry("invalid")["diagnostic"].is_object());

    let no_sessions = kernel.list_sessions(&Default::default()).unwrap();
    assert!(no_sessions.sessions.is_empty());
    let ha_view = "/v1/plugins/home-assistant/view-state";
    assert_eq!(host_request(&app, "GET", ha_view, Value::Null).await.0, StatusCode::OK);
    let call_ha = |confirmed| host_request(&app, "POST", "/v1/plugins/home-assistant/ui-call",
        json!({"tool":"ha.set_device","op_id":"front-door","args":{"entity_id":"lock.front_door","on":false},"confirmed":confirmed}));
    assert_eq!(call_ha(false).await.0, StatusCode::CONFLICT);
    let result = call_ha(true).await;
    assert_eq!(result.0, StatusCode::OK, "{result:?}");
    assert_eq!(result.1["is_error"], false);
    assert_eq!(call_ha(true).await, result);
    let (_, view) = host_request(&app, "GET", ha_view, Value::Null).await;
    assert!(view["live_state"]["devices"].as_array().is_some_and(|rows| rows.len() == 5));
    assert!(view["recent_records"]["events"].as_array().is_some_and(|rows| !rows.is_empty()));
    assert_eq!(view["recent_ui_calls"][0]["op_id"], "front-door");
    let audit = rusqlite::Connection::open(data.join("plugin_store.sqlite")).unwrap();
    assert_eq!(audit.query_row(
        "SELECT count(*) FROM plugin_ui_audit WHERE plugin_id='home-assistant' AND scope_key='user' AND session_uid=''",
        [], |row| row.get::<_, i64>(0),
    ).unwrap(), 1);
    assert_eq!(audit.query_row("SELECT count(*) FROM plugin_setting WHERE plugin_id='missing'",
        [], |row| row.get::<_, i64>(0)).unwrap(), 0);
    drop(audit);

    let workspace = home.join("project");
    std::fs::create_dir_all(workspace.join(".vf")).unwrap();
    std::fs::write(workspace.join(".vf/plugin.toml"), "id = \"bridge\"\nversion = \"1\"\n").unwrap();
    let addr = kernel.open(workspace.clone(), HostInjection::default()).await.unwrap();
    kernel.refresh_workspace_plugins(&addr).await.unwrap();
    let shadow = kernel.snapshot(&addr).unwrap().plugins.into_iter().find(|plugin| plugin["plugin_id"] == "bridge").unwrap();
    assert_eq!(shadow["diagnostic"]["pointer"], "/id");
    assert_eq!(shadow["disabled"], true);
    let other = home.join("other-project");
    std::fs::create_dir_all(&other).unwrap();
    let direct_addr = kernel.open(other, HostInjection::default()).await.unwrap();
    let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();
    let mut direct_events = kernel.subscribe(&direct_addr, Cursor::Live).unwrap();

    let ops = json!([
        {"op":"put","collection":"recipes","key":"snow","value":{"title":"Snow"}},
        {"op":"put","collection":"subjects","key":"fox","value":{"title":"Fox"}}
    ]);
    let committed = bridge_rpc(&app, "docs.batch", json!({"scope":"user","ops":ops})).await;
    assert_eq!(committed[0]["rev"], 1);
    assert_eq!(committed[1]["rev"], 1);
    let bad = bridge_rpc(&app, "docs.batch", json!({"scope":"user","ops":[ops[0],
        {"op":"delete","collection":"undeclared","key":"a","expected_rev":1}
    ]})).await;
    assert_eq!(bad["code"], -32600);
    tokio::time::advance(Duration::from_millis(50)).await;
    for stream in [&mut events, &mut direct_events] {
        loop {
            if let ServerEvent::PluginViewPatch(patch) = stream.next().await.unwrap().ev
                && !patch.user_docs.is_empty()
            {
                assert_eq!(patch.plugin_id, "bridge");
                assert_eq!(patch.user_docs["recipes"]["snow"].rev, 1);
                assert!(!patch.user_docs.contains_key("subjects"));
                break;
            }
        }
    }
    let gone = bridge_rpc(&app, "docs.delete", json!({"scope":"user","collection":"recipes","key":"snow","expected_rev":1})).await;
    assert_eq!(gone, json!({"rev":2,"value":null}));
    assert_eq!(bridge_rpc(&app, "docs.list", json!({"scope":"user","collection":"recipes"})).await, json!({}));
    assert_eq!(bridge_rpc(&app, "docs.put", json!({"scope":"user","collection":"recipes","key":"snow","value":true})).await["rev"], 3);
    let large = "a".repeat(200 * 1024);
    let wide = bridge_rpc(&app, "docs.batch", json!({"scope":"user","ops":[
        {"op":"put","collection":"recipes","key":"large","value":large},
        {"op":"put","collection":"subjects","key":"large","value":large}
    ]})).await;
    assert_eq!(wide[0]["value"].as_str().unwrap().len(), 200 * 1024);
    assert_eq!(wide[1]["value"].as_str().unwrap().len(), 200 * 1024);


    kernel.dispatch(KernelCommand::Prompt {
        addr: direct_addr.clone(), op: OpId("tools".into()), content: vec![ContentPart::Text { text: "Hello".into() }],
        expected_head: None, turn_key: None, plan_implement: false,
    }).await.unwrap();
    next_done(&mut direct_events).await;
    let offered = model.offered.lock().unwrap().clone();
    assert!(offered.iter().any(|name| name == "bridge.generate"));
    assert!(!offered.iter().any(|name| name == "bridge.rpc"));
    let catalog = bridge_rpc(&app, "vf.image.catalog", json!({"model":"image-model"})).await;
    assert_eq!(catalog["models"][0]["id"], "image-model");
    assert_eq!(catalog["loras"][0]["model"], "image-model");
    assert_eq!(bridge_rpc(&app, "vf.image.plan", json!({"request":{"prompt":"fixture"}})).await["peak_bytes"], 42);

    model.offered.lock().unwrap().clear();
    let run = |addr: &SessionAddr, key: &str, count: usize, input_blob: Option<&str>| KernelCommand::RunPluginTool {
        addr: addr.clone(), op: OpId(key.into()), plugin: "bridge".into(), tool: "bridge.generate".into(),
        args: json!({"key":key,"count":count,"input_blob":input_blob}), summary: "Generate fixture images".into(),
    };
    let first = run(&direct_addr, "batch", 16, None);
    let ack = kernel.dispatch(first.clone()).await.unwrap();
    assert!(ack.run.is_some());
    assert!(kernel.dispatch(first).await.unwrap().duplicate);
    direct_result(&kernel, &direct_addr, &mut direct_events).await;
    assert!(model.offered.lock().unwrap().is_empty(), "direct run called the model");
    {
        let submitted = model.submitted.lock().unwrap();
        assert_eq!(submitted.len(), 16);
        assert!(submitted.iter().all(|request| request["seed"].as_u64().is_some_and(|seed| seed < 1 << 53)));
        assert_eq!(submitted.iter().map(|request| request["idempotency_key"].as_str().unwrap())
            .collect::<std::collections::BTreeSet<_>>().len(), 16);
    }
    let path = format!("/v1/plugins/bridge/receipts?with_attachments=true&session={}", direct_addr.session);
    let (status, media) = host_request(&app, "GET", &path, Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{media}");
    let attachments = media[0]["attachments"].as_array().unwrap();
    assert_eq!(attachments.len(), 16);
    for (i, image) in attachments.iter().enumerate() {
        assert_eq!(image["meta"]["ordinal"], i + 1);
        assert_eq!(image["meta"]["provenance"]["cell"], i);
        assert_eq!(image["width"], 2);
        assert_eq!(image["height"], 3);
    }
    assert_eq!(media[0]["summary"]["args"]["count"], 16);
    assert_eq!(media[0]["summary"]["session_archived"], false);
    assert!(media[0]["summary"]["session_title"].is_string());
    let hash = attachments[0]["blob_hash"].as_str().unwrap();
    let plan = bridge_rpc(&app, "vf.image.plan", json!({"request":{"operation":"upscale"},"input_blob":hash})).await;
    assert!(plan["request"]["input"].as_str().unwrap().starts_with("data:image/gif;base64,"));
    let call = media[0]["call_node_id"].as_i64().unwrap();
    assert!(!media_patch(&mut direct_events, call).await.attachments[0].pinned);
    for pinned in [true, false] {
        assert_eq!(bridge_rpc(&app, "blobs.pin", json!({"blob_hash":hash,"pinned":pinned})).await["pinned"], pinned);
        assert_eq!(media_patch(&mut direct_events, call).await.attachments[0].pinned, pinned);
    }
    assert!(kernel.snapshot(&direct_addr).unwrap().nodes.iter().any(|node|
        node.body.starts_with("Fixture recipe\n#1 seed") && node.body.contains("\n#16 seed")));
    kernel.set_permission_mode(&direct_addr.session, PermissionMode::Ask).unwrap();
    kernel.dispatch(run(&direct_addr, "upscale", 1, Some(hash))).await.unwrap();
    direct_result(&kernel, &direct_addr, &mut direct_events).await;
    assert!(model.submitted.lock().unwrap().last().unwrap()["input"].as_str().unwrap().starts_with("data:image/gif;base64,"));
    model.stages.lock().unwrap().push_back(json!({"stage":"denoising","step":1,"total_steps":3}));
    kernel.dispatch(run(&direct_addr, "cancel-batch", 4, None)).await.unwrap();
    loop {
        if let ServerEvent::RunProgress { stage: RunProgressStage::WaitingJob { backend_stage: Some(stage), .. }, .. } =
            direct_events.next().await.unwrap().ev
        {
            assert_eq!(stage, "1/4 · denoising");
            break;
        }
    }
    kernel.dispatch(KernelCommand::Cancel { addr: direct_addr.clone() }).await.unwrap();
    loop {
        if let ServerEvent::RunState { phase, .. } = direct_events.next().await.unwrap().ev {
            assert_eq!(phase, RunPhase::Aborted);
            break;
        }
    }
    assert_eq!(model.submitted.lock().unwrap().len(), 18);
    kernel.set_permission_mode(&direct_addr.session, PermissionMode::Plan).unwrap();
    let before_plan = kernel.snapshot(&direct_addr).unwrap().nodes.len();
    assert_eq!(kernel.dispatch(run(&direct_addr, "plan", 1, None)).await.unwrap_err().code(), "plan_mode");
    assert_eq!(kernel.snapshot(&direct_addr).unwrap().nodes.len(), before_plan);

    let db = rusqlite::Connection::open(data.join("harness.sqlite")).unwrap();
    db.execute("WITH RECURSIVE ids(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM ids WHERE i<70)
        INSERT INTO node(session_id,kind,created_ms)
        SELECT session.id,'tool_call',9223372036854775000 FROM ids JOIN session ON uid=?1", [&direct_addr.session]).unwrap();
    db.execute("INSERT INTO plugin_receipt_index(call_node_id,plugin_id,tool_name,session_id,branch_id,status,created_ms)
        SELECT id,'bridge','edit',session_id,'main','done',created_ms FROM node WHERE created_ms=9223372036854775000", []).unwrap();
    drop(db);
    let (_, media) = host_request(&app, "GET", &path, Value::Null).await;
    assert_eq!(media.as_array().unwrap().len(), 2);
    let (_, view) = host_request(&app, "GET", "/v1/plugins/bridge/view-state", Value::Null).await;
    assert_eq!(view["recent_receipts"].as_array().unwrap().len(), 64);
    assert_eq!(view["recent_media_receipts"].as_array().unwrap().len(), 2);

    let sessions = kernel.list_sessions(&Default::default()).unwrap().sessions;
    let session = sessions.iter().find(|session| session.uid == direct_addr.session).unwrap();
    kernel.update_session(&direct_addr.session, vf_harness::kernel::sessions::SessionUpdate {
        expected_meta_rev: session.meta_rev, archived: Some(true), title: None, force: false, cwd: None,
    }).unwrap();
    assert_eq!(kernel.dispatch(run(&direct_addr, "archived", 1, None)).await.unwrap_err().code(), "session_archived");
    let team = kernel.dispatch(KernelCommand::CreateTeam {
        op: OpId("bridge-team".into()), workspace: workspace.display().to_string(),
        preset: vf_harness_proto::events::TeamPreset::WorkspaceWrite, brief: "Hello".into(), selection: None, session_uid: None,
        attachments: Vec::new(),
    }).await.unwrap().result.unwrap();
    let team_addr = SessionAddr { session: team["lead"].as_str().unwrap().into(), branch: "main".into() };
    assert_eq!(kernel.dispatch(run(&team_addr, "team", 1, None)).await.unwrap_err().code(), "team_session");

    assert_eq!(host_request(&app, "POST", "/v1/settings", json!({"plugin_id":"bridge","enabled":false})).await.0,
        StatusCode::NO_CONTENT);
    assert_eq!(host_request(&app, "GET", "/v1/plugins/bridge/view-state", Value::Null).await.0, StatusCode::NOT_FOUND);
    assert_eq!(host_request(&app, "POST", "/v1/settings", json!({"plugin_id":"bridge","enabled":true})).await.0,
        StatusCode::NO_CONTENT);
    let cross_site = route(app.clone(), Request::builder().method("POST").uri("/v1/plugins/bridge/reload")
        .header("origin", "https://example.com").header("sec-fetch-site", "cross-site")
        .body(Body::empty()).unwrap()).await;
    assert_eq!(cross_site.status(), StatusCode::FORBIDDEN);
    assert_eq!(host_request(&app, "POST", "/v1/plugins/bridge/reload", Value::Null).await.0, StatusCode::OK);
    let health = registry.global_service_health(HOME).unwrap();
    assert_eq!(health.borrow().view(), vf_harness_proto::events::ServiceHealthView::Running);
    std::fs::remove_dir_all(home.join("plugins")).unwrap();
    let (status, settings) = host_request(&app, "GET", "/v1/settings", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(settings["global_plugins"], json!([]));
    assert!(registry.published_global_plugin_ids().is_empty());
    assert_eq!(health.borrow().view(), vf_harness_proto::events::ServiceHealthView::Stopped);
    kernel.shutdown().await;
    drop(clock);
    assert!(clock_guard.await.unwrap().is_err());
}

#[test]
fn studio_gallery_failure_expressions_match_contract() {
    use vf_harness_proto::expr::{EvalBudget, EvalContext, eval_expr};

    let manifest: Value = toml::from_str(include_str!("../../../plugins/image-studio/plugin.toml")).unwrap();
    let gallery = manifest["view"]
        .as_array()
        .unwrap()
        .iter()
        .find(|view| view["id"] == "gallery")
        .unwrap();
    let failure_section = &gallery["spec"]["sections"][1];
    let failure_list = failure_section["children"]
        .as_array()
        .unwrap()
        .iter()
        .find(|child| child["kind"] == "list")
        .unwrap();
    let list_source = failure_list["source"].as_str().unwrap();
    let templates = failure_list["templates"].as_array().unwrap();
    let budget = EvalBudget::default();
    let local = json!({});

    let visible_actions = |receipt: &Value, doc: &Value| -> (String, Vec<String>) {
        let item_ctx = EvalContext { doc, local: &local, item: Some(receipt) };
        let matched: Vec<&Value> = templates
            .iter()
            .filter(|template| {
                eval_expr(template["when"].as_str().unwrap(), &item_ctx, &budget).unwrap() == json!(true)
            })
            .collect();
        assert_eq!(matched.len(), 1, "expected exactly one failure template to match: {receipt}");
        let tone = matched[0]["tone"].as_str().unwrap().to_string();
        let labels = matched[0]["actions"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|button| match button.get("when").and_then(Value::as_str) {
                Some(expr) => eval_expr(expr, &item_ctx, &budget).unwrap() == json!(true),
                None => true,
            })
            .map(|button| button["label"].as_str().unwrap().to_string())
            .collect();
        (tone, labels)
    };

    let explicit_fail = json!({
        "call_node_id": 13,
        "tool_name": "studio.generate",
        "summary": { "args": { "prompt": "Coast" }, "task": { "total": 1, "done": 0, "cancelled": false, "error": "OOM" } }
    });
    let workbench_fail = json!({
        "call_node_id": 12,
        "tool_name": "studio.generate",
        "summary": { "args": { "base": "workbench" }, "task": { "total": 1, "done": 0, "cancelled": false, "error": "OOM" } }
    });
    let partial_fail = json!({
        "call_node_id": 14,
        "tool_name": "studio.generate",
        "summary": { "args": { "prompt": "Coast", "params": { "count": 3 } }, "task": { "total": 3, "done": 1, "cancelled": false, "error": "OOM" } }
    });
    let cancelled_run = json!({
        "call_node_id": 11,
        "tool_name": "studio.generate",
        "summary": { "args": { "prompt": "Coast" }, "task": { "total": 4, "done": 0, "cancelled": true, "error": "Stopped" } }
    });
    let dismissed_fail = json!({
        "call_node_id": 99,
        "tool_name": "studio.generate",
        "summary": { "args": { "prompt": "Old" }, "task": { "total": 1, "done": 0, "cancelled": false, "error": "OOM" } }
    });
    let validation_err = json!({
        "call_node_id": 10,
        "tool_name": "studio.generate",
        "summary": { "args": { "prompt": "" } }
    });

    for (receipt, expected_tone, expected_actions) in [
        (&explicit_fail, "error", vec!["Retry", "Dismiss"]),
        (&workbench_fail, "error", vec!["Open Create", "Dismiss"]),
        (&partial_fail, "warning", vec!["Dismiss"]),
    ] {
        let doc = json!({
            "dismissed": { "keys": "|99|" },
            "receipts": [receipt, cancelled_run, dismissed_fail, validation_err]
        });
        let ctx = EvalContext { doc: &doc, local: &local, item: None };
        let rows = eval_expr(list_source, &ctx, &budget).unwrap();
        let rows = rows.as_array().unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["call_node_id"], receipt["call_node_id"]);
        let (tone, actions) = visible_actions(&rows[0], &doc);
        assert_eq!(tone, expected_tone);
        assert_eq!(actions, expected_actions);
    }

    let hidden_doc = json!({
        "dismissed": { "keys": "|99|" },
        "receipts": [cancelled_run, dismissed_fail, validation_err]
    });
    let hidden_ctx = EvalContext { doc: &hidden_doc, local: &local, item: None };
    assert_eq!(eval_expr(list_source, &hidden_ctx, &budget).unwrap(), json!([]));
}

#[test]
fn studio_agent_tool_schema_stays_within_byte_budget() {
    let manifest: Value = toml::from_str(include_str!("../../../plugins/image-studio/plugin.toml")).unwrap();
    let agent_tools: Vec<&Value> = manifest["capabilities"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|tool| tool.get("ui_only").and_then(Value::as_bool) != Some(true))
        .collect();
    assert_eq!(agent_tools.len(), 7);
    assert!(!agent_tools.iter().any(|tool| tool["name"] == "studio.delete_images"));

    let params_only: Vec<&Value> = agent_tools.iter().map(|tool| &tool["parameters"]).collect();
    let params_bytes = serde_json::to_string(&params_only).unwrap().len();
    assert!(
        params_bytes <= 4_000,
        "studio agent tool parameters compact JSON grew to {params_bytes} bytes (limit 4000)"
    );

    let full_schema: Vec<Value> = agent_tools
        .iter()
        .map(|tool| json!({
            "name": tool["name"],
            "description": tool["description"],
            "parameters": tool["parameters"],
        }))
        .collect();
    let full_bytes = serde_json::to_string(&full_schema).unwrap().len();
    assert!(
        full_bytes <= 4_800,
        "studio agent tool full compact JSON grew to {full_bytes} bytes (limit 4800)"
    );
}

/// An image page with a long prompt shows cut texts, while its settings and its recipe get the full
/// words from the stored metadata. The workbench state holds the words of a run only once.
#[tokio::test]
async fn studio_image_with_a_long_prompt_opens_restores_and_saves_as_a_recipe() {
    const CHILD: &str = "VF_TEST_STUDIO_LONG_PROMPT_HOME";
    let Some(home) = std::env::var_os(CHILD).map(PathBuf::from) else {
        let dir = tempfile::tempdir().unwrap();
        let mut child = tokio::process::Command::new(std::env::current_exe().unwrap());
        child.args(["--exact", "studio_image_with_a_long_prompt_opens_restores_and_saves_as_a_recipe", "--nocapture"])
            .env(CHILD, dir.path())
            .env("VESPERFORGE_HOME", dir.path())
            .env("RUST_MIN_STACK", (16 << 20).to_string())
            .kill_on_drop(true);
        let output = tokio::time::timeout(Duration::from_secs(120), child.output()).await
            .expect("studio long prompt subprocess did not exit").unwrap();
        assert_child_passed(&output);
        return;
    };

    let root = home.join("workspace");
    let data = home.join("data");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::create_dir_all(&data).unwrap();
    write_studio_plugin(&home.join("plugins").join(STUDIO), "");
    let trust = Arc::new(TrustStore::json_file(data.join("plugin-trust.json")).unwrap());
    let host = PluginHost::for_workspaces(trust).with_js_worker(env!("CARGO_BIN_EXE_vesperforge-harness"));
    let backend = Arc::new(Scripted { distinct_images: true, ..Scripted::default() });
    let kernel = SessionKernel::start_with_plugin_host(KernelConfig {
        data_dir: data, model: backend.clone(), streams: None, log_poll: None,
        registry: Arc::new(Registry::new(builtin::core_contributions(PermissionMode::FullAccess))),
    }, Arc::new(host)).unwrap();
    let addr = kernel.open(root, HostInjection::default()).await.unwrap();
    let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();
    studio_view(&kernel, &addr, |state| state["live_state"]["workbench"]["recipe_name"] == "Untitled").await;

    let prompt = "雪原の港".repeat(10 * 1024);
    assert!(prompt.len() > 100 * 1024);
    let generate = |op: &str, args: Value| KernelCommand::RunPluginTool {
        addr: addr.clone(), op: OpId(op.into()), plugin: STUDIO.into(), tool: "studio.generate".into(),
        args, summary: "Generate".into(),
    };
    kernel.dispatch(generate("long-first", json!({"prompt": prompt}))).await.unwrap();
    next_done(&mut events).await;

    let mut serial = 0;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"open","value":{"target":"image","path":"#1"}})).await;
    let opened = studio_view(&kernel, &addr, |state| state["live_state"]["image"]["ref"] == "#1").await;
    let image = &opened["live_state"]["image"];
    assert!(image.to_string().len() <= 48 * 1024);
    for text in [&image["prompt"], &image["frozen"][0]["text"]] {
        let shown = text.as_str().unwrap().strip_suffix('…').expect("a long text is cut");
        assert!(prompt.starts_with(shown));
    }

    studio_call(&kernel, &mut serial, "workbench", json!({"op":"use_settings","image":"#1"})).await;
    // A refresh reports a failed publish, so check its reply before waiting for the new state.
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"refresh"})).await;
    let restored = studio_view(&kernel, &addr, |state| state["live_state"]["workbench"]["run_positive"] == prompt.as_str()).await;
    let shown = restored["live_state"]["workbench"].to_string().len();
    assert!(shown <= prompt.len() + 48 * 1024, "the workbench state repeats the prompt in {shown} bytes");
    kernel.dispatch(generate("long-again", json!({"base":"workbench"}))).await.unwrap();
    next_done(&mut events).await;
    let sent: Vec<_> = backend.submitted.lock().unwrap().iter().map(|request| request["prompt"].clone()).collect();
    assert_eq!(sent, [prompt.as_str(), prompt.as_str()]);

    studio_call(&kernel, &mut serial, "workbench", json!({"op":"save_as_recipe","image":"#1","value":"Long"})).await;
    studio_call(&kernel, &mut serial, "workbench", json!({"op":"open","value":{"target":"recipe","path":"long"}})).await;
    studio_view(&kernel, &addr, |state| state["live_state"]["detail"]["order"].as_array().into_iter().flatten()
        .any(|row| row["positive"] == prompt.as_str())).await;
    kernel.shutdown().await;
}

#[tokio::test]
async fn studio_upscale_fences_agent_across_sessions_while_direct_run_uses_ui_caller() {
    const CHILD: &str = "VF_TEST_STUDIO_UPSCALE_FENCE_HOME";
    let Some(home) = std::env::var_os(CHILD).map(PathBuf::from) else {
        let dir = tempfile::tempdir().unwrap();
        let mut child = tokio::process::Command::new(std::env::current_exe().unwrap());
        child.args(["--exact", "studio_upscale_fences_agent_across_sessions_while_direct_run_uses_ui_caller", "--nocapture"])
            .env(CHILD, dir.path())
            .env("VESPERFORGE_HOME", dir.path())
            .env("RUST_MIN_STACK", (16 << 20).to_string())
            .kill_on_drop(true);
        let output = tokio::time::timeout(Duration::from_secs(120), child.output()).await
            .expect("studio upscale fence subprocess did not exit").unwrap();
        assert_child_passed(&output);
        return;
    };

    let root = home.join("workspace");
    let data = home.join("data");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::create_dir_all(&data).unwrap();
    let studio = home.join("plugins").join(STUDIO);
    write_studio_plugin(&studio, "");

    let trust = Arc::new(TrustStore::json_file(data.join("plugin-trust.json")).unwrap());
    let host = PluginHost::for_workspaces(trust).with_js_worker(env!("CARGO_BIN_EXE_vesperforge-harness"));
    let backend = Arc::new(Scripted { distinct_images: true, ..Scripted::default() });
    let kernel = SessionKernel::start_with_plugin_host(KernelConfig {
        data_dir: data, model: backend.clone(), streams: None, log_poll: None,
        registry: Arc::new(Registry::new(builtin::core_contributions(PermissionMode::FullAccess))),
    }, Arc::new(host)).unwrap();

    let addr_a = kernel.open(root.clone(), HostInjection::default()).await.unwrap();
    let addr_b = kernel.open(root, HostInjection::default()).await.unwrap();
    let mut events_a = kernel.subscribe(&addr_a, Cursor::Live).unwrap();
    let mut events_b = kernel.subscribe(&addr_b, Cursor::Live).unwrap();

    studio_view(&kernel, &addr_a, |state| state["live_state"]["workbench"]["recipe_name"] == "Untitled").await;

    // Generate image #1 in session A.
    kernel.dispatch(KernelCommand::RunPluginTool {
        addr: addr_a.clone(),
        op: OpId("studio-gen-a".into()),
        plugin: STUDIO.into(),
        tool: "studio.generate".into(),
        args: json!({"prompt": "harbor dawn"}),
        summary: "Generate".into(),
    }).await.unwrap();
    loop {
        if let ServerEvent::RunState { phase: RunPhase::Done, .. } = events_a.next().await.unwrap().ev {
            break;
        }
    }
    assert_eq!(backend.submitted.lock().unwrap().len(), 1);

    // Agent call from session B must be rejected by the calling-session fence.
    kernel.dispatch(KernelCommand::Prompt {
        addr: addr_b.clone(),
        op: OpId("agent-upscale-b".into()),
        content: vec![ContentPart::Text {
            text: json!({"studio_fixture_tool": "studio.upscale", "image": "#1", "model": "upscale-model", "scale": 2}).to_string(),
        }],
        expected_head: None,
        turn_key: None,
        plan_implement: false,
    }).await.unwrap();
    loop {
        if let ServerEvent::RunState { phase: RunPhase::Done, .. } = events_b.next().await.unwrap().ev {
            break;
        }
    }
    assert!(
        kernel.snapshot(&addr_b).unwrap().nodes.iter().any(|node| node.body.contains("unavailable in this chat")),
        "expected cross-session agent upscale to be rejected by session fence"
    );
    assert_eq!(backend.submitted.lock().unwrap().len(), 1);

    // Page-initiated RunPluginTool from session B receives Caller::Ui and session_uid: None, succeeding globally.
    kernel.dispatch(KernelCommand::RunPluginTool {
        addr: addr_b.clone(),
        op: OpId("ui-upscale-b".into()),
        plugin: STUDIO.into(),
        tool: "studio.upscale".into(),
        args: json!({"image": "#1", "model": "upscale-model", "scale": 2}),
        summary: "Upscale #1".into(),
    }).await.unwrap();
    loop {
        if let ServerEvent::RunState { phase: RunPhase::Done, .. } = events_b.next().await.unwrap().ev {
            break;
        }
    }
    let submitted = backend.submitted.lock().unwrap();
    assert_eq!(submitted.len(), 2);
    assert_eq!(submitted[1]["operation"], "upscale");
    drop(submitted);
    kernel.shutdown().await;
}

#[tokio::test]
async fn studio_delete_images_via_delete_tool_fences_agent_across_sessions() {
    const CHILD: &str = "VF_TEST_STUDIO_DELETE_FENCE_HOME";
    let Some(home) = std::env::var_os(CHILD).map(PathBuf::from) else {
        let dir = tempfile::tempdir().unwrap();
        let mut child = tokio::process::Command::new(std::env::current_exe().unwrap());
        child.args(["--exact", "studio_delete_images_via_delete_tool_fences_agent_across_sessions", "--nocapture"])
            .env(CHILD, dir.path())
            .env("VESPERFORGE_HOME", dir.path())
            .env("RUST_MIN_STACK", (16 << 20).to_string())
            .kill_on_drop(true);
        let output = tokio::time::timeout(Duration::from_secs(120), child.output()).await
            .expect("studio delete fence subprocess did not exit").unwrap();
        assert_child_passed(&output);
        return;
    };

    let root = home.join("workspace");
    let data = home.join("data");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::create_dir_all(&data).unwrap();
    let studio = home.join("plugins").join(STUDIO);
    write_studio_plugin(&studio, "");

    let trust = Arc::new(TrustStore::json_file(data.join("plugin-trust.json")).unwrap());
    let host = PluginHost::for_workspaces(trust).with_js_worker(env!("CARGO_BIN_EXE_vesperforge-harness"));
    let backend = Arc::new(Scripted { distinct_images: true, ..Scripted::default() });
    let kernel = SessionKernel::start_with_plugin_host(KernelConfig {
        data_dir: data, model: backend.clone(), streams: None, log_poll: None,
        registry: Arc::new(Registry::new(builtin::core_contributions(PermissionMode::FullAccess))),
    }, Arc::new(host)).unwrap();

    let addr_a = kernel.open(root.clone(), HostInjection::default()).await.unwrap();
    let addr_b = kernel.open(root, HostInjection::default()).await.unwrap();
    let mut events_a = kernel.subscribe(&addr_a, Cursor::Live).unwrap();
    let mut events_b = kernel.subscribe(&addr_b, Cursor::Live).unwrap();

    studio_view(&kernel, &addr_a, |state| state["live_state"]["workbench"]["recipe_name"] == "Untitled").await;

    // Generate image #1 in session A.
    kernel.dispatch(KernelCommand::RunPluginTool {
        addr: addr_a.clone(),
        op: OpId("studio-gen-del-a".into()),
        plugin: STUDIO.into(),
        tool: "studio.generate".into(),
        args: json!({"prompt": "harbor dusk"}),
        summary: "Generate".into(),
    }).await.unwrap();
    loop {
        if let ServerEvent::RunState { phase: RunPhase::Done, .. } = events_a.next().await.unwrap().ev {
            break;
        }
    }

    // Agent in session B cannot delete session A's image #1 via studio.delete(target: "images").
    kernel.dispatch(KernelCommand::Prompt {
        addr: addr_b.clone(),
        op: OpId("agent-del-b".into()),
        content: vec![ContentPart::Text {
            text: json!({"studio_fixture_tool": "studio.delete", "target": "images", "ordinals": [1]}).to_string(),
        }],
        expected_head: None,
        turn_key: None,
        plan_implement: false,
    }).await.unwrap();
    loop {
        match events_b.next().await.unwrap().ev {
            ServerEvent::ApprovalRequested { approval, .. } => {
                kernel.dispatch(KernelCommand::Resolve {
                    approval,
                    decision: ApprovalDecision::AllowSession,
                }).await.unwrap();
            }
            ServerEvent::RunState { phase: RunPhase::Done, .. } => break,
            _ => {}
        }
    }
    assert!(
        kernel.snapshot(&addr_b).unwrap().nodes.iter().any(|node| node.body.contains("unavailable in this chat")),
        "expected cross-session agent studio.delete(images) to be rejected by session fence"
    );

    // Agent in session A can delete its own image #1.
    kernel.dispatch(KernelCommand::Prompt {
        addr: addr_a.clone(),
        op: OpId("agent-del-a".into()),
        content: vec![ContentPart::Text {
            text: json!({"studio_fixture_tool": "studio.delete", "target": "images", "ordinals": [1]}).to_string(),
        }],
        expected_head: None,
        turn_key: None,
        plan_implement: false,
    }).await.unwrap();
    loop {
        match events_a.next().await.unwrap().ev {
            ServerEvent::ApprovalRequested { approval, .. } => {
                kernel.dispatch(KernelCommand::Resolve {
                    approval,
                    decision: ApprovalDecision::AllowSession,
                }).await.unwrap();
            }
            ServerEvent::RunState { phase: RunPhase::Done, .. } => break,
            _ => {}
        }
    }
    assert!(
        kernel.snapshot(&addr_a).unwrap().nodes.iter().any(|node| node.body.contains("Deleted 1 image")),
        "expected same-session agent studio.delete(images) to succeed"
    );

    kernel.shutdown().await;
}

#[tokio::test(start_paused = true)]
async fn state_publish_allows_512kib_rejects_oversize_without_permission_error_and_keeps_record_limit() {
    const CHILD: &str = "VF_TEST_LIVE_LIMIT_CHILD";
    let home = if let Ok(path) = std::env::var(CHILD) {
        PathBuf::from(path)
    } else {
        let dir = tempfile::tempdir().unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "state_publish_allows_512kib_rejects_oversize_without_permission_error_and_keeps_record_limit", "--nocapture"])
            .env(CHILD, dir.path()).env("VESPERFORGE_HOME", dir.path())
            .output().unwrap();
        assert_child_passed(&output);
        return;
    };
    let (clock, held) = std::sync::mpsc::channel::<()>();
    let clock_guard = tokio::task::spawn_blocking(move || held.recv());
    let manifest = r#"
id = "bridge"
version = "1"
entry = "worker.js"
[capabilities]
slots = ["page"]
state = true
tools = [
  { name = "bridge.rpc", class = "read", ui_only = true, description = "Call a fixture method.", parameters = { type = "object" } },
]
[capabilities.records]
streams = ["events"]
max_mb = 2
retention_days = 7
[service]
autostart = true
[[view]]
id = "main"
title = "Main"
data = { payload = "state.payload" }
[view.spec]
sections = [{ kind = "section", title = "Main" }]
"#;
    let path = home.join("plugins/bridge");
    std::fs::create_dir_all(&path).unwrap();
    std::fs::write(path.join("plugin.toml"), manifest).unwrap();
    std::fs::write(path.join("worker.js"), BRIDGE_WORKER).unwrap();
    let kernel = SessionKernel::start_with_permission_mode(KernelConfig {
        data_dir: home.join("state/harness"), model: Arc::new(Scripted::default()), streams: None, log_poll: None,
        registry: Arc::new(Registry::new(builtin::core_contributions(PermissionMode::SandboxAuto))),
    }, Some(PermissionMode::SandboxAuto)).unwrap();
    let app = vf_harness::front::web::router(kernel.clone());
    assert_eq!(host_request(&app, "POST", "/v1/plugins/bridge/reload", Value::Null).await.0, StatusCode::OK);

    let live_limit = vf_harness_proto::limits::MAX_PLUGIN_LIVE_STATE_BYTES;
    let ok_payload = "x".repeat(live_limit - 2);
    assert_eq!(json!(ok_payload).to_string().len(), live_limit);
    let ok = bridge_rpc(&app, "state.publish", json!({"entity_id":"payload","state":ok_payload})).await;
    assert!(ok.is_null(), "expected exact 512 KiB state.publish to succeed, got {ok}");
    let (status, view) = host_request(&app, "GET", "/v1/plugins/bridge/view-state", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(view["live_state"]["payload"].as_str().unwrap().len(), live_limit - 2);

    let too_large = "x".repeat(live_limit - 1);
    assert_eq!(json!(too_large).to_string().len(), live_limit + 1);
    let err = bridge_rpc(&app, "state.publish", json!({"entity_id":"payload","state":too_large})).await;
    assert_eq!(err["code"], -32000, "oversized state.publish must fail with limit error code, got {err}");
    let msg = err["message"].as_str().unwrap_or_default();
    assert!(msg.contains("512 KiB"), "expected byte limit error for oversized state.publish, got {err}");
    assert!(!msg.contains("is not allowed") && !msg.contains("denied"),
        "oversized state.publish must not report a permission error, got {err}");
    let (_, after_reject) = host_request(&app, "GET", "/v1/plugins/bridge/view-state", Value::Null).await;
    assert_eq!(after_reject["live_state"]["payload"].as_str().unwrap().len(), live_limit - 2,
        "rejected state.publish must not overwrite previous state");

    let rec_limit = 64 * 1024;
    let rec_ok = "r".repeat(rec_limit - 2);
    assert_eq!(json!(rec_ok).to_string().len(), rec_limit);
    let rec_ok_reply = bridge_rpc(&app, "records.append", json!({
        "records": [{"stream":"events","entity_id":"e1","ts_ms":1,"payload":rec_ok}]
    })).await;
    assert!(rec_ok_reply.is_null(), "expected exact 64 KiB records.append to succeed, got {rec_ok_reply}");

    let rec_too_large = "r".repeat(rec_limit - 1);
    assert_eq!(json!(rec_too_large).to_string().len(), rec_limit + 1);
    let rec_err = bridge_rpc(&app, "records.append", json!({
        "records": [{"stream":"events","entity_id":"e1","ts_ms":2,"payload":rec_too_large}]
    })).await;
    assert_eq!(rec_err["code"], -32000, "oversized records.append must fail with limit error code, got {rec_err}");
    let rec_msg = rec_err["message"].as_str().unwrap_or_default();
    assert!(rec_msg.contains("64 KiB"), "expected records.append to keep its 64 KiB limit, got {rec_err}");

    kernel.shutdown().await;
    drop(clock);
    let _ = clock_guard.await;
}

#[tokio::test(start_paused = true)]
async fn view_state_and_sse_filter_user_docs_by_view_data_bindings() {
    const CHILD: &str = "VF_TEST_DOC_FILTER_CHILD";
    let home = if let Ok(path) = std::env::var(CHILD) {
        PathBuf::from(path)
    } else {
        let dir = tempfile::tempdir().unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "view_state_and_sse_filter_user_docs_by_view_data_bindings", "--nocapture"])
            .env(CHILD, dir.path()).env("VESPERFORGE_HOME", dir.path())
            .output().unwrap();
        assert_child_passed(&output);
        return;
    };
    let (clock, held) = std::sync::mpsc::channel::<()>();
    let clock_guard = tokio::task::spawn_blocking(move || held.recv());
    let unbound_manifest = r#"
id = "unbound"
version = "1"
entry = "worker.js"
[capabilities]
slots = ["page"]
state = true
tools = [
  { name = "unbound.rpc", class = "read", ui_only = true, description = "Call a fixture method.", parameters = { type = "object" } },
]
[capabilities.docs]
user = ["unused"]
[service]
autostart = true
[[view]]
id = "main"
title = "Main"
data = { marker = "state.marker" }
[view.spec]
sections = [{ kind = "section", title = "Main" }]
"#;
    let bound_manifest = r#"
id = "bridge"
version = "1"
entry = "worker.js"
[capabilities]
slots = ["page"]
state = true
tools = [
  { name = "bridge.rpc", class = "read", ui_only = true, description = "Call a fixture method.", parameters = { type = "object" } },
]
[capabilities.docs]
user = ["notes", "other"]
[service]
autostart = true
[[view]]
id = "main"
title = "Main"
data = { notes = "docs.user.notes" }
[view.spec]
sections = [{ kind = "section", title = "Main" }]
"#;
    for (id, manifest, worker) in [
        ("unbound", unbound_manifest, BRIDGE_WORKER.replace("bridge.rpc", "unbound.rpc")),
        ("bridge", bound_manifest, BRIDGE_WORKER.to_owned()),
    ] {
        let path = home.join("plugins").join(id);
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(path.join("plugin.toml"), manifest).unwrap();
        std::fs::write(path.join("worker.js"), worker).unwrap();
    }
    let kernel = SessionKernel::start_with_permission_mode(KernelConfig {
        data_dir: home.join("state/harness"), model: Arc::new(Scripted::default()), streams: None, log_poll: None,
        registry: Arc::new(Registry::new(builtin::core_contributions(PermissionMode::SandboxAuto))),
    }, Some(PermissionMode::SandboxAuto)).unwrap();
    let app = vf_harness::front::web::router(kernel.clone());
    assert_eq!(host_request(&app, "POST", "/v1/plugins/unbound/reload", Value::Null).await.0, StatusCode::OK);
    assert_eq!(host_request(&app, "POST", "/v1/plugins/bridge/reload", Value::Null).await.0, StatusCode::OK);

    // Seed 3,000 docs into the unbound plugin's user collection.
    let conn = rusqlite::Connection::open(home.join("state/harness/plugin_store.sqlite")).unwrap();
    conn.execute(
        "WITH RECURSIVE ids(i) AS (SELECT 0 UNION ALL SELECT i+1 FROM ids WHERE i<2999)
         INSERT INTO plugin_doc (plugin_id,collection,doc_key,rev,deleted,updated_ms,value_json)
         SELECT 'unbound','unused',printf('doc_%04d', i),1,0,1,printf('{\"i\":%d}', i) FROM ids",
        [],
    ).unwrap();
    drop(conn);
    let (status, unbound_view) = host_request(&app, "GET", "/v1/plugins/unbound/view-state", Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{unbound_view}");
    assert!(unbound_view.get("user_docs").is_none(), "unbound plugin view must omit user_docs, got {}", unbound_view.get("user_docs").unwrap());

    // Seed both collections on the partially bound plugin.
    let bound_docs = kernel.plugin_documents("bridge", None).unwrap();
    bound_docs.put("notes", "n1", None, json!({"text":"keep"})).unwrap();
    bound_docs.put("other", "o1", None, json!({"text":"hide"})).unwrap();
    let (status, bound_view) = host_request(&app, "GET", "/v1/plugins/bridge/view-state", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(bound_view["user_docs"]["notes"]["n1"]["value"]["text"], "keep");
    assert!(bound_view["user_docs"].get("other").is_none(), "unbound collection must not appear in view-state");

    let workspace = home.join("project");
    std::fs::create_dir_all(&workspace).unwrap();
    let addr = kernel.open(workspace, HostInjection::default()).await.unwrap();
    let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();

    // Unbound docs.put must not emit a user_docs SSE patch.
    let unbound_rpc = |method: &str, params: Value| host_request(&app, "POST", "/v1/plugins/unbound/ui-call",
        json!({"tool":"unbound.rpc","op_id":uuid::Uuid::new_v4().to_string(),"args":{"method":method,"params":params}}));
    let (status, put_body) = unbound_rpc("docs.put", json!({"scope":"user","collection":"unused","key":"extra","value":{"i":3000}})).await;
    assert_eq!(status, StatusCode::OK);
    let put_doc: Value = serde_json::from_str(put_body["content"].as_str().unwrap()).unwrap();
    assert_eq!(put_doc["rev"], 1, "unbound docs.put must succeed, got {put_doc}");
    assert_eq!(put_doc["value"], json!({"i": 3000}));
    assert_eq!(unbound_rpc("state.publish", json!({"entity_id":"marker","state":"done"})).await.0, StatusCode::OK);
    tokio::time::advance(Duration::from_millis(50)).await;
    loop {
        if let ServerEvent::PluginViewPatch(patch) = events.next().await.unwrap().ev {
            assert!(patch.user_docs.is_empty(), "unbound collection must not emit user_docs patch: {:?}", patch.user_docs.keys().collect::<Vec<_>>());
            if patch.plugin_id == "unbound" && patch.live_state.get("marker") == Some(&json!("done")) {
                break;
            }
        }
    }

    // Partially bound docs.put emits only the bound collection.
    assert_eq!(bridge_rpc(&app, "docs.put", json!({"scope":"user","collection":"other","key":"o2","value":{"text":"drop"}})).await["rev"], 1);
    assert_eq!(bridge_rpc(&app, "docs.put", json!({"scope":"user","collection":"notes","key":"n2","value":{"text":"send"}})).await["rev"], 1);
    tokio::time::advance(Duration::from_millis(50)).await;
    loop {
        if let ServerEvent::PluginViewPatch(patch) = events.next().await.unwrap().ev
            && patch.plugin_id == "bridge"
        {
            assert!(!patch.user_docs.contains_key("other"), "unbound collection leaked into SSE patch");
            if !patch.user_docs.is_empty() {
                assert_eq!(patch.user_docs["notes"]["n2"].rev, 1);
                break;
            }
        }
    }

    // Hot-reload unbinding a collection before the 50 ms coalescing tick drops the stale doc patch while preserving other fields.
    assert_eq!(bridge_rpc(&app, "docs.put", json!({"scope":"user","collection":"notes","key":"n3","value":{"text":"stale"}})).await["rev"], 1);
    let rebound_manifest = bound_manifest.replace("data = { notes = \"docs.user.notes\" }", "data = { marker = \"state.marker\" }");
    std::fs::write(home.join("plugins/bridge/plugin.toml"), rebound_manifest).unwrap();
    assert_eq!(host_request(&app, "POST", "/v1/plugins/bridge/reload", Value::Null).await.0, StatusCode::OK);
    assert_eq!(bridge_rpc(&app, "state.publish", json!({"entity_id":"marker","state":"after-reload"})).await, Value::Null);
    tokio::time::advance(Duration::from_millis(50)).await;
    loop {
        if let ServerEvent::PluginViewPatch(patch) = events.next().await.unwrap().ev
            && patch.plugin_id == "bridge"
        {
            assert!(patch.user_docs.is_empty(), "reloaded plugin must not flush previously bound collection: {:?}", patch.user_docs.keys().collect::<Vec<_>>());
            if patch.live_state.get("marker") == Some(&json!("after-reload")) {
                break;
            }
        }
    }

    kernel.shutdown().await;
    drop(clock);
    let _ = clock_guard.await;
}

#[tokio::test(start_paused = true)]
async fn workspace_view_state_and_sse_filter_docs_by_view_data_bindings() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let data = root.join("data");
    std::fs::create_dir(&data).unwrap();
    let trust = Arc::new(TrustStore::json_file(data.join("plugin-trust.json")).unwrap());
    let workspace = root.join("workspace");
    let unbound_manifest = r#"
id = "ws-unbound"
version = "1"
entry = "worker.js"
[capabilities]
slots = ["page"]
state = true
tools = [
  { name = "ws-unbound.rpc", class = "read", ui_only = true, description = "Call a fixture method.", parameters = { type = "object" } },
]
[capabilities.docs]
workspace = ["unused"]
[service]
autostart = true
[[view]]
id = "main"
title = "Main"
data = { marker = "state.marker" }
[view.spec]
sections = [{ kind = "section", title = "Main" }]
"#;
    let bound_manifest = r#"
id = "ws-bound"
version = "1"
entry = "worker.js"
[capabilities]
slots = ["page"]
state = true
tools = [
  { name = "ws-bound.rpc", class = "read", ui_only = true, description = "Call a fixture method.", parameters = { type = "object" } },
]
[capabilities.docs]
workspace = ["notes", "other"]
[service]
autostart = true
[[view]]
id = "main"
title = "Main"
data = { notes = "docs.workspace.notes" }
[view.spec]
sections = [{ kind = "section", title = "Main" }]
"#;
    for (id, manifest, tool) in [
        ("ws-unbound", unbound_manifest, "ws-unbound.rpc"),
        ("ws-bound", bound_manifest, "ws-bound.rpc"),
    ] {
        let path = PathBuf::from(".vf/plugins").join(id);
        let target = workspace.join(&path);
        std::fs::create_dir_all(&target).unwrap();
        std::fs::write(target.join("plugin.toml"), manifest).unwrap();
        std::fs::write(target.join("worker.js"), BRIDGE_WORKER.replace("bridge.rpc", tool)).unwrap();
        let preview = PluginPreview::read(&workspace, &path).unwrap();
        trust.grant(&workspace, id, &preview.content_hash).unwrap();
    }
    let host = PluginHost::for_workspaces(trust).with_js_worker(env!("CARGO_BIN_EXE_vesperforge-harness"));
    let kernel = SessionKernel::start_with_plugin_host(KernelConfig {
        data_dir: data, model: Arc::new(Scripted::default()), streams: None, log_poll: None,
        registry: Arc::new(Registry::new(builtin::core_contributions(PermissionMode::FullAccess))),
    }, Arc::new(host)).unwrap();
    let app = vf_harness::front::web::router(kernel.clone());
    let (clock, held) = std::sync::mpsc::channel::<()>();
    let clock_guard = tokio::task::spawn_blocking(move || held.recv());

    let addr = kernel.open(workspace.clone(), HostInjection::default()).await.unwrap();
    kernel.plugin_documents("ws-unbound", Some(&workspace)).unwrap()
        .put("unused", "u1", None, json!({"text":"hide"})).unwrap();
    let bound_docs = kernel.plugin_documents("ws-bound", Some(&workspace)).unwrap();
    bound_docs.put("notes", "n1", None, json!({"text":"keep"})).unwrap();
    bound_docs.put("other", "o1", None, json!({"text":"hide"})).unwrap();

    let (status, unbound_view) = host_request(&app, "GET", &format!("/v1/sessions/{}/plugins/ws-unbound/view-state", addr.session), Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{unbound_view}");
    assert!(unbound_view.get("workspace_docs").is_none(), "unbound workspace plugin must omit workspace_docs, got {unbound_view}");

    let (status, bound_view) = host_request(&app, "GET", &format!("/v1/sessions/{}/plugins/ws-bound/view-state", addr.session), Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{bound_view}");
    assert_eq!(bound_view["workspace_docs"]["notes"]["n1"]["value"]["text"], "keep");
    assert!(bound_view["workspace_docs"].get("other").is_none(), "unbound workspace collection must not appear in view-state");

    let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();
    let call = |id: &str, tool: &str, method: &str, params: Value| {
        let app = app.clone();
        let uri = format!("/v1/sessions/{}/plugins/{id}/ui-call", addr.session);
        let body = json!({"tool": tool, "op_id": uuid::Uuid::new_v4().to_string(), "args": {"method": method, "params": params}});
        async move { host_request(&app, "POST", &uri, body).await }
    };
    let (status, put_body) = call("ws-unbound", "ws-unbound.rpc", "docs.put",
        json!({"scope":"workspace","collection":"unused","key":"u2","value":{"text":"still-hidden"}})).await;
    assert_eq!(status, StatusCode::OK);
    let put_doc: Value = serde_json::from_str(put_body["content"].as_str().unwrap()).unwrap();
    assert_eq!(put_doc["rev"], 1, "unbound workspace docs.put must succeed, got {put_doc}");
    assert_eq!(call("ws-unbound", "ws-unbound.rpc", "state.publish",
        json!({"entity_id":"marker","state":"done"})).await.0, StatusCode::OK);
    tokio::time::advance(Duration::from_millis(50)).await;
    loop {
        if let ServerEvent::PluginViewPatch(patch) = events.next().await.unwrap().ev {
            assert!(patch.docs.is_empty(), "unbound workspace collection must not emit docs patch: {:?}", patch.docs.keys().collect::<Vec<_>>());
            if patch.plugin_id == "ws-unbound" && patch.live_state.get("marker") == Some(&json!("done")) {
                break;
            }
        }
    }

    let (status, other_body) = call("ws-bound", "ws-bound.rpc", "docs.put",
        json!({"scope":"workspace","collection":"other","key":"o2","value":{"text":"drop"}})).await;
    assert_eq!(status, StatusCode::OK);
    let other_doc: Value = serde_json::from_str(other_body["content"].as_str().unwrap()).unwrap();
    assert_eq!(other_doc["rev"], 1);
    let (status, notes_body) = call("ws-bound", "ws-bound.rpc", "docs.put",
        json!({"scope":"workspace","collection":"notes","key":"n2","value":{"text":"send"}})).await;
    assert_eq!(status, StatusCode::OK);
    let notes_doc: Value = serde_json::from_str(notes_body["content"].as_str().unwrap()).unwrap();
    assert_eq!(notes_doc["rev"], 1);
    tokio::time::advance(Duration::from_millis(50)).await;
    loop {
        if let ServerEvent::PluginViewPatch(patch) = events.next().await.unwrap().ev
            && patch.plugin_id == "ws-bound"
        {
            assert!(!patch.docs.contains_key("other"), "unbound workspace collection leaked into SSE patch");
            if !patch.docs.is_empty() {
                assert_eq!(patch.docs["notes"]["n2"].rev, 1);
                break;
            }
        }
    }

    kernel.shutdown().await;
    drop(clock);
    let _ = clock_guard.await;
}

/// A kernel whose only global plugin is the bridge, with 200 KB of provenance per image.
struct Global { kernel: SessionKernel, app: axum::Router, model: Arc<Scripted>, data: PathBuf, _clock: std::sync::mpsc::Sender<()> }

impl Global {
    /// The plugin home is process-wide, so each test runs again in its own process.
    fn home(test: &str) -> Option<PathBuf> {
        const CHILD: &str = "VF_TEST_GLOBAL_TASK_HOME";
        if let Some(home) = std::env::var_os(CHILD).map(PathBuf::from) {
            let item = "provenance: {cell, call: serial, words: \"n\".repeat(200000)}, display: {title: args.key + cell}";
            let worker = BRIDGE_WORKER.replace("provenance: {cell}", item).replace("\"fixture\"", "args.key").replace("const items", "serial++\nconst items");
            let plugin = home.join("plugins/bridge");
            std::fs::create_dir_all(&plugin).unwrap();
            for (name, text) in [("plugin.toml", BRIDGE_MANIFEST), ("worker.js", &worker)] { std::fs::write(plugin.join(name), text).unwrap(); }
            return Some(home);
        }
        let dir = tempfile::tempdir().unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", test, "--nocapture"])
            .env(CHILD, dir.path()).env("VESPERFORGE_HOME", dir.path()).output().unwrap();
        assert_child_passed(&output);
        None
    }

    fn start(data: PathBuf, model: Arc<Scripted>) -> Self {
        let (clock, held) = std::sync::mpsc::channel::<()>();
        tokio::task::spawn_blocking(move || held.recv());
        let kernel = SessionKernel::start_with_permission_mode(KernelConfig {
            data_dir: data.clone(), model: model.clone(), streams: None, log_poll: None,
            registry: Arc::new(Registry::new(builtin::core_contributions(PermissionMode::FullAccess))),
        }, Some(PermissionMode::FullAccess)).unwrap();
        Self { app: vf_harness::front::web::router(kernel.clone()), kernel, model, data, _clock: clock }
    }

    /// Stops this process and starts another that finds its open tasks under a dead owner.
    async fn restart(self) -> Self {
        self.kernel.shutdown().await;
        self.sql().execute("UPDATE plugin_task SET owner='former-host' WHERE finished_ms IS NULL", []).unwrap();
        Self::start(self.data.clone(), self.model.clone())
    }

    async fn open(&self) -> SessionAddr {
        let project = self.data.with_extension("project");
        std::fs::create_dir_all(&project).unwrap();
        self.kernel.open(project, HostInjection::default()).await.unwrap()
    }

    async fn submit(&self, op: &str, count: u32) -> (StatusCode, Value) {
        let call = json!({"op_id":op,"tool":"bridge.generate","args":{"key":op,"count":count}});
        host_request(&self.app, "POST", "/v1/plugins/bridge/tasks", call).await
    }

    async fn cancel(&self, task: &Value, target: Value) -> (StatusCode, Value) {
        host_request(&self.app, "POST", &format!("/v1/plugins/bridge/tasks/{}/cancel", task["task_id"].as_str().unwrap()), target).await
    }

    /// Lets `done` images finish and holds the one after them.
    fn hold_after(&self, done: usize) {
        let mut stages = vec![Value::Null; done];
        stages.resize(done + 100, json!({"stage":"denoising","step":1,"total_steps":3}));
        *self.model.stages.lock().unwrap() = stages.into();
    }

    async fn state(&self) -> Value { host_request(&self.app, "GET", "/v1/plugins/bridge/view-state", Value::Null).await.1 }

    /// Moves the clock by polls until the first task runs image `index`, or no task is left without one.
    async fn view(&self, index: Option<u32>) -> Value {
        for _ in 0..80 {
            let view = self.state().await;
            let task = &view["active_tasks"][0];
            if index.map_or(task.is_null(), |index| task["item_index"] == index && task["stage"] == "denoising") { return view; }
            tokio::time::advance(Duration::from_millis(250)).await;
        }
        panic!("the task did not reach {index:?}");
    }

    /// Moves the clock by polls until the table lists only `tasks`.
    async fn lists(&self, tasks: Value) {
        for _ in 0..80 {
            if each(&self.state().await["active_tasks"], "/task_id") == each(&tasks, "/task_id") { return; }
            tokio::time::advance(Duration::from_millis(250)).await;
        }
        panic!("the table did not become {tasks}");
    }

    /// Ends every task and gives each a fixed time in queue order.
    async fn finish(&self) -> Value {
        self.model.stages.lock().unwrap().clear();
        self.view(None).await;
        self.sql().execute("UPDATE plugin_task SET finished_ms=seq", []).unwrap();
        self.state().await["recent_media_receipts"].take()
    }

    fn prompts(&self) -> Vec<Value> { each(&json!(*self.model.submitted.lock().unwrap()), "/prompt") }

    fn sql(&self) -> rusqlite::Connection { rusqlite::Connection::open(self.data.join("harness.sqlite")).unwrap() }
}

fn each(rows: &Value, field: &str) -> Vec<Value> {
    rows.as_array().unwrap().iter().map(|row| row.pointer(field).cloned().unwrap_or_default()).collect()
}

#[tokio::test(start_paused = true)]
async fn global_tasks_queue_in_order_without_writing_to_any_chat() {
    let Some(home) = Global::home("global_tasks_queue_in_order_without_writing_to_any_chat") else { return };
    for chat in ["none", "solo", "team"] {
        let host = Global::start(home.join(chat), Arc::default());
        if chat != "none" { host.open().await; }
        if chat == "team" {
            let team = host.kernel.dispatch(KernelCommand::CreateTeam {
                op: OpId("team".into()), workspace: host.data.with_extension("project").display().to_string(),
                preset: vf_harness_proto::events::TeamPreset::WorkspaceWrite, brief: "Hello".into(), selection: None,
                session_uid: None, attachments: Vec::new(),
            }).await.unwrap().result.unwrap();
            let lead = SessionAddr { session: team["lead"].as_str().unwrap().into(), branch: "main".into() };
            next_done(&mut host.kernel.subscribe(&lead, Cursor::After(0)).unwrap()).await;
        }
        let sql = host.sql();
        let chat_rows = || ["session", "node", "run", "change_log"].map(|table|
            sql.query_row(&format!("SELECT count(*) FROM {table}"), [], |row| row.get::<_, i64>(0)).unwrap());
        let before = chat_rows();
        assert_eq!(before[0] == 0, chat == "none");

        host.hold_after(0);
        let mut global_stream = (chat == "none").then(|| host.kernel.subscribe_global_plugins());
        assert_eq!(host.submit("empty", 0).await.0, StatusCode::BAD_REQUEST);
        let (first, retry) = tokio::join!(host.submit("op-0", 1), host.submit("op-0", 1));
        let mut tasks = each(&json!([first.1, retry.1]), "/task_id");
        assert_eq!(tasks.pop().unwrap(), tasks[0]);
        for index in 1..9 { tasks.push(host.submit(&format!("op-{index}"), 1).await.1["task_id"].take()); }
        let (status, full) = host.submit("op-9", 1).await;
        assert_eq!((status, &full["code"]), (StatusCode::TOO_MANY_REQUESTS, &json!("queue_full")));
        let (status, replay) = host.submit("op-3", 1).await;
        assert_eq!((status, &replay["task_id"]), (StatusCode::OK, &tasks[3]));
        assert_eq!(host.submit("op-3", 2).await.0, StatusCode::CONFLICT);

        let view = host.view(Some(1)).await;
        assert_eq!(each(&view["active_tasks"], "/task_id"), tasks);
        assert_eq!(each(&view["active_tasks"], "/call_node_id"), vec![Value::Null; 9]);
        assert_eq!(host.prompts(), ["op-0"]);
        assert_eq!(host.cancel(&json!({"task_id":tasks[1]}), json!({})).await.1["status"], "cancelled");
        let ran = ["op-0", "op-2", "op-3", "op-4", "op-5", "op-6", "op-7", "op-8"];
        assert_eq!(each(&host.finish().await, "/summary/args/key"), ran.into_iter().rev().collect::<Vec<_>>());
        assert_eq!(host.prompts(), ran);
        // Ten earlier requests reached the tool. The retries and the one that found the queue full did not.
        host.submit("last", 1).await;
        host.finish().await;
        let last = bridge_rpc(&host.app, "receipts.lookup", json!({"ordinal":9,"include_global":true})).await;
        assert_eq!(last["meta"]["provenance"]["call"], 111);
        if let Some(mut stream) = global_stream.take() {
            let patch = stream.next().await.expect("global plugin patch without a session");
            assert_eq!(patch.plugin_id, "bridge");
        }
        assert_eq!(chat_rows(), before, "{chat}");
        host.kernel.shutdown().await;
    }
}

#[tokio::test(start_paused = true)]
async fn a_global_task_view_carries_the_submission_operation_id() {
    let Some(home) = Global::home("a_global_task_view_carries_the_submission_operation_id") else { return };
    let host = Global::start(home, Arc::default());
    host.hold_after(0);
    let (status, task) = host.submit("op-view", 1).await;
    assert_eq!(status, StatusCode::OK);
    let view = host.view(Some(1)).await;
    assert_eq!(view["active_tasks"][0]["task_id"], task["task_id"]);
    assert_eq!(view["active_tasks"][0]["op_id"], "op-view");
    host.finish().await;
    host.kernel.shutdown().await;
}

#[tokio::test(start_paused = true)]
async fn a_cancelled_and_restarted_global_task_keeps_its_finished_images() {
    let Some(home) = Global::home("a_cancelled_and_restarted_global_task_keeps_its_finished_images") else { return };
    let host = Global::start(home.join("state"), Arc::default());
    let addr = host.open().await;
    host.hold_after(1);
    let task = host.submit("batch", 4).await.1;
    host.submit("second", 1).await;
    let items = host.view(Some(2)).await["active_tasks"][0]["items"].take();
    assert_eq!(each(&items, "/status"), ["done", "running", "queued", "queued"]);
    assert_eq!(each(&items, "/meta/provenance/title"), ["batch0", "batch1", "batch2", "batch3"]);
    assert_eq!(host.cancel(&task, json!({"slot_id":"slot-09"})).await.0, StatusCode::NOT_FOUND);
    host.model.lost_cancels.store(2, Ordering::Relaxed);
    for slot in ["slot-00", "slot-01"] { assert_eq!(host.cancel(&task, json!({"slot_id":slot})).await.1["slots"][0]["status"], "done"); }
    host.view(Some(3)).await;
    assert_eq!(*host.model.cancels.lock().unwrap(), [2, 2, 2], "the next image waits for the remote job to end");
    host.kernel.shutdown().await;
    let sql = host.sql();
    assert_eq!(sql.execute("UPDATE plugin_task SET owner='former-host' WHERE finished_ms IS NULL", []).unwrap(), 2);
    // The second task had a job on another image service.
    sql.execute_batch("UPDATE plugin_task SET endpoint='former-service' WHERE op_id='second';
        UPDATE plugin_task_slot SET job_id='former-job' WHERE task=2;").unwrap();
    let host = Global::start(host.data.clone(), host.model.clone());
    let mut events = host.kernel.subscribe(&addr, Cursor::Live).unwrap();
    let rows = host.finish().await;
    assert_eq!(host.prompts(), ["batch", "batch", "batch", "batch", "second"], "every image is submitted once");
    assert_eq!(each(&rows, "/summary/args/key"), ["second", "batch"]);
    let receipt = &rows[1];
    assert_eq!((&receipt["task_id"], &receipt["status"]), (&task["task_id"], &json!("done")));
    assert_eq!(receipt["summary"]["task"], json!({"total":4,"done":3,"cancelled":true}));
    assert_eq!(each(&receipt["summary"]["slots"], "/status"), ["done", "cancelled", "done", "done"]);
    // The images share their pixels and keep their own metadata. Lists carry only the summary.
    let pixels = &receipt["attachments"][0]["blob_hash"];
    assert_eq!(each(&receipt["attachments"], "/blob_hash"), vec![pixels.clone(); 3]);
    assert_eq!(each(&receipt["attachments"], "/meta/provenance"), [0, 2, 3].map(|cell| json!({"title":format!("batch{cell}")})));
    for (ordinal, cell) in [(1, 0), (2, 2), (3, 3)] {
        let found = bridge_rpc(&host.app, "receipts.lookup", json!({"ordinal":ordinal,"include_global":true})).await;
        assert_eq!(found["meta"]["provenance"]["cell"], cell);
        assert_eq!(found["meta"]["provenance"]["words"].as_str().unwrap().len(), 200_000);
    }
    assert!(sql.execute("UPDATE plugin_task_blob SET meta_json='{}'", []).is_err());

    // The table loses a task only in the patch that carries its receipt.
    tokio::time::advance(Duration::from_millis(50)).await;
    loop {
        let ServerEvent::PluginViewPatch(patch) = events.next().await.unwrap().ev else { continue };
        let Some(active) = patch.active_tasks else { continue };
        assert_eq!(active.is_empty(), patch.task_receipts.iter().any(|receipt| receipt.summary["args"]["key"] == "second"));
        if active.is_empty() { break; }
    }
    // A pin changes every receipt with the same pixels.
    bridge_rpc(&host.app, "blobs.pin", json!({"blob_hash":pixels,"pinned":true})).await;
    tokio::time::advance(Duration::from_millis(50)).await;
    let ServerEvent::PluginViewPatch(patch) = events.next().await.unwrap().ev else { panic!("no pin patch") };
    let pinned: Vec<_> = patch.task_receipts.iter().map(|receipt| receipt.attachments.iter().filter(|image| image.pinned).count()).collect();
    assert_eq!(pinned, [3, 1]);
    host.kernel.shutdown().await;
}

#[tokio::test(start_paused = true)]
async fn a_global_task_records_how_each_image_ended() {
    let Some(home) = Global::home("a_global_task_records_how_each_image_ended") else { return };
    let host = Global::start(home.join("state"), Arc::default());
    // The second image fails and the third is cancelled.
    host.hold_after(1);
    host.model.stages.lock().unwrap().insert(1, json!("out_of_memory"));
    let task = host.submit("mixed", 3).await.1;
    host.view(Some(3)).await;
    host.cancel(&task, json!({"slot_id":"slot-02"})).await;
    let mixed = host.finish().await[0].take();
    assert_eq!(mixed["status"], "failed");
    assert_eq!(each(&mixed["summary"]["slots"], "/status"), ["done", "failed", "cancelled"]);
    assert_eq!(mixed["summary"]["task"], json!({"total":3,"done":1,"cancelled":true,"error":"Image generation failed (out_of_memory)."}));
    // The cancel request gets the answer of another job and the image was already finished.
    host.hold_after(0);
    let task = host.submit("late", 2).await.1;
    host.view(Some(1)).await;
    host.model.lost_cancels.store(1, Ordering::Relaxed);
    host.model.stages.lock().unwrap().clear();
    host.cancel(&task, json!({})).await;
    let late = host.finish().await[0].take();
    assert_eq!((&late["status"], each(&late["summary"]["slots"], "/status")), (&json!("done"), vec![json!("done"), json!("cancelled")]));
    // The service answers neither the cancel nor the check of twelve polls, then comes back.
    host.hold_after(1);
    let task = host.submit("away", 2).await.1;
    host.submit("next", 1).await;
    host.view(Some(2)).await;
    host.model.lost_replies.store(24, Ordering::Relaxed);
    host.cancel(&task, json!({})).await;
    let rows = host.finish().await;
    assert_eq!((&rows[0]["summary"]["args"]["key"], &rows[0]["status"]), (&json!("next"), &json!("done")));
    assert_eq!(each(&rows[1]["summary"]["slots"], "/status"), ["done", "failed"]);
    assert_eq!(rows[1]["summary"]["task"]["error"], "image service unreachable");
    assert_eq!(host.prompts().iter().filter(|key| **key == "next").count(), 1, "each lost poll sends the cancel again");
    host.kernel.shutdown().await;
}

#[tokio::test(start_paused = true)]
async fn a_cancel_settles_a_submit_that_got_no_answer() {
    let Some(home) = Global::home("a_cancel_settles_a_submit_that_got_no_answer") else { return };
    for restart in [false, true] {
        let mut host = Global::start(home.join(restart.to_string()), Arc::default());
        host.model.lost_replies.store(1, Ordering::Relaxed);
        let task = host.submit("lost", 2).await.1;
        while host.prompts().is_empty() { tokio::task::yield_now().await; }
        assert_eq!(host.cancel(&task, json!({"slot_id":"slot-00"})).await.1["slots"][0]["status"], "running");
        if restart { host = host.restart().await; }
        let rows = host.finish().await;
        assert_eq!(each(&rows[0]["summary"]["slots"], "/status"), ["cancelled", "done"]);
        let keys = each(&json!(*host.model.submitted.lock().unwrap()), "/idempotency_key");
        assert_eq!((keys.len(), keys[0] == keys[1], keys[1] == keys[2]), (3, true, false));
        assert_eq!(*host.model.cancels.lock().unwrap(), [2], "the next image waits for the job of the lost submit");
        host.kernel.shutdown().await;
    }
}

#[tokio::test(start_paused = true)]
async fn a_restarted_job_ends_without_its_deleted_input() {
    let Some(home) = Global::home("a_restarted_job_ends_without_its_deleted_input") else { return };
    for (cancel, ended) in [(false, "done"), (true, "cancelled")] {
        let host = Global::start(home.join(ended), Arc::default());
        host.submit("source", 1).await;
        let input = host.finish().await[0]["attachments"][0]["blob_hash"].take();
        host.hold_after(0);
        let call = json!({"op_id":"edit","tool":"bridge.generate","args":{"key":"edit","count":1,"input_blob":input}});
        let task = host_request(&host.app, "POST", "/v1/plugins/bridge/tasks", call).await.1;
        host.view(Some(1)).await;
        let selector = json!({"selectors":[{"blob_hash":input,"include_global":true}]});
        assert_eq!(bridge_rpc(&host.app, "receipts.delete_attachments", selector).await, json!({"deleted":1}));
        if cancel { host.cancel(&task, json!({})).await; }
        let host = host.restart().await;
        host.finish().await;
        let edit = host.state().await["recent_receipts"][0].take();
        assert_eq!((&edit["task_id"], &edit["status"]), (&task["task_id"], &json!(ended)));
        assert_eq!(host.model.submitted.lock().unwrap().len(), 2, "the restart submits nothing");
        host.kernel.shutdown().await;
    }
}

#[tokio::test(start_paused = true)]
async fn a_submit_without_an_answer_keeps_its_input_until_the_job_is_known() {
    let Some(home) = Global::home("a_submit_without_an_answer_keeps_its_input_until_the_job_is_known") else { return };
    let host = Global::start(home.join("state"), Arc::new(Scripted { distinct_images: true, ..Default::default() }));
    host.submit("source", 1).await;
    let input = host.finish().await[0]["attachments"][0]["blob_hash"].take();
    let (lower, upper) = (input.as_str().unwrap().to_owned(), input.as_str().unwrap().to_ascii_uppercase());
    let edit = |op: &str| json!({"op_id":op,"tool":"bridge.generate","args":{"key":op,"count":1,"input_blob":upper}});
    let stored = |host: &Global| {
        host.sql().execute("UPDATE upload_pin SET expires_ms=0", []).unwrap();
        host.kernel.blobs().collect_garbage().unwrap();
        host.kernel.blobs().get(input.as_str().unwrap()).unwrap().map(|(_, mime)| mime)
    };
    host.model.lost_replies.store(1, Ordering::Relaxed);
    let task = host_request(&host.app, "POST", "/v1/plugins/bridge/tasks", edit("edit")).await.1;
    let waits = host_request(&host.app, "POST", "/v1/plugins/bridge/tasks", edit("waits")).await.1;
    while host.model.submitted.lock().unwrap().len() < 2 { tokio::task::yield_now().await; }
    // A task stores the hash in lower case. A stored row in upper case still names the same image.
    let raise = "UPDATE plugin_task_slot SET item_json=replace(item_json,?1,?2) WHERE instr(item_json,?1)";
    assert_eq!(host.sql().execute(raise, [&lower, &upper]).unwrap(), 2);
    let selector = json!({"selectors":[{"blob_hash":input,"include_global":true}]});
    assert_eq!(bridge_rpc(&host.app, "receipts.delete_attachments", selector).await, json!({"deleted":1}));
    assert_eq!(stored(&host).as_deref(), Some("image/gif"));
    assert_eq!(host.cancel(&task, json!({})).await.1["slots"][0]["status"], "running");

    let host = host.restart().await;
    host.finish().await;
    let sent = host.model.submitted.lock().unwrap().clone();
    assert_eq!(sent.len(), 3, "an image that only waited keeps no input");
    assert!(sent[1]["input"].as_str().unwrap().starts_with("data:image/gif;base64,"));
    assert_eq!(sent[1], sent[2], "the restart sends the same request");
    assert_eq!(*host.model.cancels.lock().unwrap(), [3], "the job of the lost submit is stopped");
    let ended = host.state().await["recent_receipts"].take();
    for (task, status) in [(&task, "cancelled"), (&waits, "failed")] {
        let row = ended.as_array().unwrap().iter().find(|row| row["task_id"] == task["task_id"]).unwrap();
        assert_eq!(row["status"], status);
    }
    assert_eq!(stored(&host), None, "the ended image releases its input");
    host.kernel.shutdown().await;
}

#[tokio::test(start_paused = true)]
async fn processes_share_one_queue_and_continue_the_tasks_of_a_dead_one() {
    let Some(home) = Global::home("processes_share_one_queue_and_continue_the_tasks_of_a_dead_one") else { return };
    let a = Global::start(home.join("state"), Arc::default());
    let b = Global::start(home.join("state"), a.model.clone());
    let mut events = a.kernel.subscribe(&a.open().await, Cursor::Live).unwrap();
    a.hold_after(0);
    let one = a.submit("one", 1).await.1;
    let two = b.submit("two", 1).await.1;
    let three = a.submit("three", 1).await.1;
    let four = a.submit("four", 1).await.1;
    // A retry from another process never lists the task there, and that process can still cancel it.
    assert_eq!(b.submit("four", 1).await.1["task_id"], four["task_id"]);
    assert_eq!(each(&b.state().await["active_tasks"], "/task_id"), [two["task_id"].clone()]);
    assert_eq!(b.cancel(&four, json!({})).await.1["status"], "cancelled");
    // The cancelled task leaves the other process while the first one still runs.
    let left = json!([one, three]);
    a.lists(left.clone()).await;
    tokio::time::advance(Duration::from_millis(50)).await;
    loop {
        let ServerEvent::PluginViewPatch(patch) = events.next().await.unwrap().ev else { continue };
        if patch.active_tasks.is_some_and(|tasks| each(&json!(tasks), "/task_id") == each(&left, "/task_id")) { break; }
    }
    assert_eq!(a.prompts(), ["one"]);
    a.model.stages.lock().unwrap().clear();
    b.view(None).await;
    a.finish().await;
    assert_eq!(a.prompts(), ["one", "two", "three"]);

    a.hold_after(0);
    a.submit("five", 1).await;
    let six = b.submit("six", 1).await.1;
    let seven = b.submit("seven", 1).await.1;
    a.view(Some(1)).await;
    a.cancel(&seven, json!({})).await;
    b.lists(json!([six])).await;
    a.kernel.shutdown().await;
    let owner = a.data.join(format!("locks/proc-{}.lock", a.kernel.owner()));
    drop(a);
    let offline = Global::start(b.data.clone(), Arc::new(Scripted { offline: true, ..Default::default() }));
    assert!(owner.exists(), "a process without an image service leaves the tasks to others");
    assert_eq!(each(&b.finish().await, "/summary/args/key"), ["six", "five", "three", "two", "one"]);
    assert_eq!(b.prompts(), ["one", "two", "three", "five", "six"]);
    assert!(!owner.exists());
    offline.kernel.shutdown().await;
    b.kernel.shutdown().await;
}

#[tokio::test(start_paused = true)]
async fn processes_call_the_tool_once_for_a_place_in_the_queue() {
    let Some(home) = Global::home("processes_call_the_tool_once_for_a_place_in_the_queue") else { return };
    let a = Global::start(home.join("state"), Arc::default());
    let b = Global::start(home.join("state"), a.model.clone());
    a.hold_after(0);
    let (first, second) = tokio::join!(a.submit("same", 1), b.submit("same", 1));
    assert_eq!(first.1["task_id"], second.1["task_id"]);
    for index in 0..7 { a.submit(&format!("fill-{index}"), 1).await; }
    let (first, second) = tokio::join!(a.submit("left", 1), b.submit("right", 1));
    assert_eq!([first.0, second.0].iter().filter(|status| **status == StatusCode::TOO_MANY_REQUESTS).count(), 1);
    a.model.stages.lock().unwrap().clear();
    b.view(None).await;
    a.finish().await;
    // Each worker counts its calls from 100. Nine tasks made nine calls before these two.
    a.submit("count-a", 1).await;
    b.submit("count-b", 1).await;
    b.view(None).await;
    let calls: i64 = a.sql().query_row("SELECT sum(json_extract(b.meta_json,'$.provenance.call')) FROM plugin_task_blob b
        JOIN plugin_task t ON t.seq=b.task WHERE t.op_id LIKE 'count-%'", [], |row| row.get(0)).unwrap();
    assert_eq!(calls, 211);
    a.kernel.shutdown().await;
    b.kernel.shutdown().await;
}

#[tokio::test(start_paused = true)]
async fn history_merges_chat_and_global_images_and_chats_never_reach_global_ones() {
    let Some(home) = Global::home("history_merges_chat_and_global_images_and_chats_never_reach_global_ones") else { return };
    let host = Global::start(home.join("state"), Arc::new(Scripted { distinct_images: true, ..Default::default() }));
    let rpc = |method, params| bridge_rpc(&host.app, method, params);
    let addr = host.open().await;
    host.kernel.dispatch(KernelCommand::RunPluginTool {
        addr: addr.clone(), op: OpId("chat".into()), plugin: "bridge".into(), tool: "bridge.generate".into(),
        args: json!({"key":"chat","count":1}), summary: "Generate".into(),
    }).await.unwrap();
    next_done(&mut host.kernel.subscribe(&addr, Cursor::After(0)).unwrap()).await;
    host.submit("first", 3).await;
    host.submit("second", 1).await;
    host.finish().await;
    let sql = host.sql();
    // Every row has the same time, so only the kind and the ID order them.
    sql.execute_batch("UPDATE plugin_task SET finished_ms=5, task_id=iif(seq=1,'task-1','task-10'); UPDATE plugin_receipt_index SET created_ms=5;").unwrap();
    let (mut rows, mut cursor) = (Vec::new(), json!({}));
    loop {
        (cursor["limit"], cursor["include_global"]) = (json!(1), json!(true));
        let mut page = rpc("receipts.list", cursor).await;
        let Some(row) = page["receipts"].as_array_mut().unwrap().pop() else { break };
        assert!(!rows.contains(&row), "the cursor moves forward");
        cursor = page.get("next").cloned().unwrap_or_else(|| json!({"before_ms":5,"before_node_id":row["call_node_id"]}));
        rows.push(row);
    }
    let rows = json!(rows);
    assert_eq!(each(&rows, "/summary/args/key"), ["chat", "second", "first"]);
    for node in [json!(0), Value::Null] {
        let mut cursor = json!({"before_ms":5,"before_node_id":node,"before_task_id":"task-10","include_global":true});
        assert_eq!(each(&rpc("receipts.list", cursor.clone()).await["receipts"], "/summary/args/key"), ["first"]);
        (cursor["before_task_id"], cursor["after_slot"]) = (json!("task-1"), json!("slot-00"));
        let resumed = rpc("receipts.list", cursor).await;
        assert_eq!(each(&resumed["receipts"][0]["attachments"], "/meta/ordinal"), [3, 4]);
    }

    // The page holds 64 of the 65 rows, and its Load older button continues at its last row.
    sql.execute_batch("CREATE TEMP TABLE n AS WITH RECURSIVE n(i) AS (SELECT 100 UNION ALL SELECT i+1 FROM n WHERE i<161) SELECT i FROM n;
        INSERT INTO plugin_task SELECT i,'task-'||i,plugin_id,'copy-'||i,fingerprint,status,owner,endpoint,created_ms,5,tool_name,summary_json,args_json
            FROM plugin_task, n WHERE seq=2;
        INSERT INTO plugin_task_slot SELECT i,slot_id,status,cancel,job_id,error,preview_json,item_json,input_mime FROM plugin_task_slot, n WHERE task=2;
        INSERT INTO plugin_task_blob SELECT i,slot_id,1000+i,recipe_hash,content_hash,mime,byte_len,summary_json,meta_json
            FROM plugin_task_blob, n WHERE task=2;").unwrap();
    let page = host.state().await;
    let rows_page = page["recent_media_receipts"].as_array().unwrap();
    assert_eq!(rows_page.len(), 64);
    let last = rows_page.last().unwrap();
    let older = json!({"before_ms":last["created_ms"],"before_node_id":last["call_node_id"],
        "before_task_id":last["task_id"],"include_global":true});
    assert_eq!(each(&rpc("receipts.list", older).await["receipts"], "/summary/args/key"), ["first"]);
    sql.execute_batch("DELETE FROM plugin_task WHERE seq>=100").unwrap();

    // Neither a session nor a call without `include_global` reaches a global image.
    let [late, gone] = [&rows[1]["attachments"][0]["blob_hash"], &rows[2]["attachments"][1]["blob_hash"]];
    for scope in [json!({}), json!({"session_uid":addr.session,"include_global":true})] {
        assert_eq!(each(&rpc("receipts.list", scope.clone()).await["receipts"], "/summary/args/key"), ["chat"]);
        for (field, value) in [("ordinal", &json!(3)), ("blob_hash", gone)] {
            let mut selector = scope.clone();
            selector[field] = value.clone();
            assert_eq!(rpc("receipts.lookup", selector.clone()).await["found"], false);
            assert_eq!(rpc("receipts.delete_attachments", json!({"selectors":[selector]})).await["code"], -32000);
        }
    }
    let path = format!("/v1/plugins/bridge/receipts?session_uid={}", addr.session);
    assert_eq!(each(&host_request(&host.app, "GET", &path, Value::Null).await.1, "/summary/args/key"), ["chat"]);
    sql.execute("UPDATE plugin_task SET finished_ms=6", []).unwrap();
    let query = serde_json::from_value(json!({"limit":1,"include_global":true})).unwrap();
    assert_eq!(host.kernel.plugin_receipts("bridge", &query).unwrap()[0].summary["args"]["key"], "chat");

    let stored = |hash: &Value| {
        sql.execute("UPDATE upload_pin SET expires_ms=0", []).unwrap();
        host.kernel.blobs().collect_garbage().unwrap();
        host.kernel.blobs().get(hash.as_str().unwrap()).unwrap().map(|(_, mime)| mime)
    };
    assert_eq!(stored(gone).as_deref(), Some("image/gif"));
    let remove = |hash: &Value| rpc("receipts.delete_attachments", json!({"selectors":[{"blob_hash":hash,"include_global":true}]}));
    assert_eq!(rpc("blobs.pin", json!({"blob_hash":late,"pinned":true})).await["pinned"], true);
    let kept = rpc("receipts.list", json!({"pinned_only":true,"include_global":true})).await;
    assert_eq!(each(&kept["receipts"], "/attachments/0/blob_hash"), [late.clone()]);
    assert_eq!(remove(late).await["message"], "kept images cannot be deleted; unkeep them first");
    assert_eq!(remove(gone).await, json!({"deleted":1}));
    assert_eq!((stored(gone), stored(late).as_deref()), (None, Some("image/gif")));
    host.kernel.shutdown().await;
}

#[tokio::test]
async fn docs_list_byte_pagination_and_studio_query_ui_call() {
    const CHILD: &str = "VF_TEST_STUDIO_QUERY_UI_CALL_HOME";
    let Some(home) = std::env::var_os(CHILD).map(PathBuf::from) else {
        let dir = tempfile::tempdir().unwrap();
        let mut child = tokio::process::Command::new(std::env::current_exe().unwrap());
        child.args(["--exact", "docs_list_byte_pagination_and_studio_query_ui_call", "--nocapture"])
            .env(CHILD, dir.path())
            .env("VESPERFORGE_HOME", dir.path())
            .env("RUST_MIN_STACK", (16 << 20).to_string())
            .kill_on_drop(true);
        let output = tokio::time::timeout(Duration::from_secs(120), child.output()).await
            .expect("studio query ui-call subprocess did not exit").unwrap();
        assert_child_passed(&output);
        return;
    };

    let root = home.join("workspace");
    let data = home.join("data");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::create_dir_all(&data).unwrap();
    write_studio_plugin(&home.join("plugins").join(STUDIO), "");
    let user_rpc_dir = home.join("plugins").join("docs-page-user");
    std::fs::create_dir_all(&user_rpc_dir).unwrap();
    std::fs::write(user_rpc_dir.join("plugin.toml"), r#"
id = "docs-page-user"
version = "1"
entry = "worker.js"
[capabilities]
slots = ["page"]
state = true
tools = [
  { name = "docs-page-user.rpc", class = "read", ui_only = true, description = "Proxy user docs RPC.", parameters = { type = "object" } },
]
[capabilities.docs]
user = ["items"]
[service]
autostart = true
[[view]]
id = "main"
title = "Main"
data = {}
[view.spec]
sections = [{ kind = "section", title = "Main" }]
"#).unwrap();
    std::fs::write(user_rpc_dir.join("worker.js"), BRIDGE_WORKER.replace("bridge.rpc", "docs-page-user.rpc")).unwrap();

    let trust = Arc::new(TrustStore::json_file(data.join("plugin-trust.json")).unwrap());
    let host = PluginHost::for_workspaces(trust.clone()).with_js_worker(env!("CARGO_BIN_EXE_vesperforge-harness"));
    let backend = Arc::new(Scripted { distinct_images: true, ..Scripted::default() });
    let registry = Arc::new(Registry::new(builtin::core_contributions(PermissionMode::FullAccess)));
    let kernel = SessionKernel::start_with_plugin_host(KernelConfig {
        data_dir: data.clone(), model: backend, streams: None, log_poll: None, registry: registry.clone(),
    }, Arc::new(host)).unwrap();
    let app = vf_harness::front::web::router(kernel.clone());
    let addr = kernel.open(root, HostInjection::default()).await.unwrap();
    studio_view(&kernel, &addr, |state| state["live_state"]["workbench"]["recipe_name"] == "Untitled").await;

    // Seed 12 parts via studio.save through real /ui-call.
    for i in 0..12 {
        let id = format!("part-{i:02}");
        let (status, body) = host_request(&app, "POST", "/v1/plugins/image-studio/ui-call", json!({
            "tool": "studio.save",
            "op_id": format!("save-{i}"),
            "args": { "target": "block", "path": id, "block": { "name": format!("Part {i:02}"), "kind": "scene", "positive": format!("prompt_{i:02}_{}", "x".repeat(48)) } }
        })).await;
        assert_eq!(status, StatusCode::OK, "save {i}: {body}");
    }

    // Verify real POST /v1/plugins/image-studio/ui-call for studio.query passes structured JSON via `content` and paginates via next_cursor.
    let mut seen_ids = std::collections::BTreeSet::new();
    let mut cursor: Option<String> = None;
    let mut query_pages = 0;
    loop {
        let mut args = json!({ "op": "collection", "category": "parts", "limit": 5 });
        if let Some(ref c) = cursor { args["cursor"] = json!(c); }
        let (status, reply) = host_request(&app, "POST", "/v1/plugins/image-studio/ui-call", json!({
            "tool": "studio.query",
            "op_id": format!("query-{query_pages}"),
            "args": args,
        })).await;
        assert_eq!(status, StatusCode::OK, "studio.query page {query_pages}: {reply}");
        assert_eq!(reply["is_error"], json!(false), "{reply}");
        let parsed: Value = serde_json::from_str(reply["content"].as_str().expect("content JSON string")).unwrap();
        assert_eq!(parsed["total"], json!(12), "{parsed}");
        assert_eq!(parsed["group_counts"]["scene"], json!(12), "{parsed}");
        let items = parsed["items"].as_array().unwrap();
        for item in items {
            let id = item["id"].as_str().unwrap().to_string();
            assert!(seen_ids.insert(id), "duplicate id across pages");
        }
        query_pages += 1;
        if parsed["has_more"] == json!(true) {
            cursor = Some(parsed["next_cursor"].as_str().expect("next_cursor").to_string());
        } else {
            assert!(parsed["next_cursor"].is_null());
            break;
        }
    }
    assert_eq!(query_pages, 3);
    assert_eq!(seen_ids.len(), 12);

    // Verify real /ui-call strips `undo` from JSON content into result["undo"] and executes stage_undo end-to-end.
    let (status, _) = host_request(&app, "POST", "/v1/plugins/image-studio/ui-call", json!({
        "tool": "studio.workbench",
        "op_id": "add-part-for-undo",
        "args": { "op": "add_part", "value": "part-00" },
    })).await;
    assert_eq!(status, StatusCode::OK);
    let (status, reset_reply) = host_request(&app, "POST", "/v1/plugins/image-studio/ui-call", json!({
        "tool": "studio.workbench",
        "op_id": "reset-stage-undo",
        "args": { "op": "reset_stage" },
    })).await;
    assert_eq!(status, StatusCode::OK, "{reset_reply}");
    assert_eq!(reset_reply["is_error"], json!(false), "{reset_reply}");
    let reset_content: Value = serde_json::from_str(reset_reply["content"].as_str().unwrap()).unwrap();
    assert!(reset_content.get("undo").is_none(), "host must strip undo from content: {reset_content}");
    let undo = &reset_reply["undo"];
    assert_eq!(undo["tool"], json!("studio.workbench"), "host must attach ViewUndo: {reset_reply}");
    assert_eq!(undo["args"]["op"], json!("stage_undo"), "{undo}");
    let (status, undo_reply) = host_request(&app, "POST", "/v1/plugins/image-studio/ui-call", json!({
        "tool": undo["tool"],
        "op_id": "exec-stage-undo",
        "args": undo["args"],
    })).await;
    assert_eq!(status, StatusCode::OK, "{undo_reply}");
    assert_eq!(undo_reply["is_error"], json!(false), "{undo_reply}");

    // Verify fill_apply returns structured JSON content through real /ui-call.
    let (status, fill_reply) = host_request(&app, "POST", "/v1/plugins/image-studio/ui-call", json!({
        "tool": "studio.workbench",
        "op_id": "fill-apply-call",
        "args": { "op": "fill_apply", "value": [] },
    })).await;
    assert_eq!(status, StatusCode::OK, "{fill_reply}");
    assert_eq!(fill_reply["is_error"], json!(false), "{fill_reply}");
    let fill_json: Value = serde_json::from_str(fill_reply["content"].as_str().unwrap()).unwrap();
    assert_eq!(fill_json["applied"], json!(0));
    assert_eq!(fill_json["conflicts"], json!([]));

    // Verify real user (SQLite) + workspace (filesystem) docs.list RPC byte pagination and strict parameter validation.
    let rpc_rel = PathBuf::from(".vf/plugins/docs-page-ws");
    let rpc_dir = home.join("workspace").join(&rpc_rel);
    std::fs::create_dir_all(&rpc_dir).unwrap();
    std::fs::write(rpc_dir.join("plugin.toml"), r#"
id = "docs-page-ws"
version = "1"
entry = "worker.js"
[capabilities]
slots = ["page"]
state = true
tools = [
  { name = "docs-page-ws.rpc", class = "read", ui_only = true, description = "Proxy workspace docs RPC.", parameters = { type = "object" } },
]
[capabilities.docs]
workspace = ["items"]
[service]
autostart = true
[[view]]
id = "main"
title = "Main"
data = {}
[view.spec]
sections = [{ kind = "section", title = "Main" }]
"#).unwrap();
    std::fs::write(rpc_dir.join("worker.js"), BRIDGE_WORKER.replace("bridge.rpc", "docs-page-ws.rpc")).unwrap();
    let preview = PluginPreview::read(&home.join("workspace"), &rpc_rel).unwrap();
    trust.grant(&home.join("workspace"), "docs-page-ws", &preview.content_hash).unwrap();
    let addr2 = kernel.open(home.join("workspace"), HostInjection::default()).await.unwrap();
    for (scope, uri, tool) in [
        ("user", "/v1/plugins/docs-page-user/ui-call".to_string(), "docs-page-user.rpc"),
        ("workspace", format!("/v1/sessions/{}/plugins/docs-page-ws/ui-call", addr2.session), "docs-page-ws.rpc"),
    ] {
        let rpc_call = |op_id: &str, method: &str, params: Value| {
            let app = app.clone();
            let uri = uri.clone();
            let body = json!({"tool":tool,"op_id":op_id,"args":{"method":method,"params":params}});
            async move { host_request(&app, "POST", &uri, body).await }
        };
        for i in 0..8 {
            let (st, b) = rpc_call(&format!("put-{scope}-{i}"), "docs.put", json!({
                "scope": scope, "collection": "items", "key": format!("k-{i:02}"),
                "value": { "pad": "y".repeat(400) },
            })).await;
            assert_eq!(st, StatusCode::OK, "{b}");
            assert_eq!(b["is_error"], json!(false), "{b}");
        }
        // Invalid max_bytes / after_key must return an RPC error, and null after_key returns non-paged map.
        let (_, bad_mb) = rpc_call(&format!("bad-mb-{scope}"), "docs.list", json!({"scope":scope,"collection":"items","max_bytes":"oops"})).await;
        let bad_mb_err: Value = serde_json::from_str(bad_mb["content"].as_str().unwrap()).unwrap();
        assert_eq!(bad_mb_err["code"], json!(-32000), "invalid max_bytes must fail: {bad_mb}");
        let (_, bad_ak) = rpc_call(&format!("bad-ak-{scope}"), "docs.list", json!({"scope":scope,"collection":"items","after_key":123})).await;
        let bad_ak_err: Value = serde_json::from_str(bad_ak["content"].as_str().unwrap()).unwrap();
        assert_eq!(bad_ak_err["code"], json!(-32000), "invalid after_key must fail: {bad_ak}");
        let (_, null_ak) = rpc_call(&format!("null-ak-{scope}"), "docs.list", json!({"scope":scope,"collection":"items","after_key":null})).await;
        assert_eq!(null_ak["is_error"], json!(false), "{null_ak}");
        let full_map: Value = serde_json::from_str(null_ak["content"].as_str().unwrap()).unwrap();
        assert_eq!(full_map.as_object().unwrap().len(), 8, "null after_key must return full map: {full_map}");
        // Byte-bounded pagination across >= 3 pages with zero gaps/duplicates.
        let mut after: Option<String> = None;
        let mut got = Vec::new();
        let mut pages = 0;
        loop {
            let mut p = json!({"scope":scope,"collection":"items","max_bytes":1024});
            if let Some(ref a) = after { p["after_key"] = json!(a); }
            let (_, resp) = rpc_call(&format!("pg-{scope}-{pages}"), "docs.list", p).await;
            assert_eq!(resp["is_error"], json!(false), "{resp}");
            let body: Value = serde_json::from_str(resp["content"].as_str().unwrap()).unwrap();
            let items = body["items"].as_array().unwrap();
            assert!(!items.is_empty());
            for row in items { got.push(row["key"].as_str().unwrap().to_string()); }
            pages += 1;
            match body["next_key"].as_str() {
                Some(k) => after = Some(k.to_string()),
                None => break,
            }
        }
        assert!(pages >= 3, "{scope}: expected >= 3 pages, got {pages}");
        assert_eq!(got, (0..8).map(|i| format!("k-{i:02}")).collect::<Vec<_>>());
    }

    kernel.shutdown().await;
}
