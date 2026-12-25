//! The exposed web routes and command wire names form a two-way contract.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use axum::Router;
use axum::http::{Method, StatusCode, header};
use serde_json::json;
use syn::visit::{self, Visit};
use syn::{Expr, ExprMethodCall, Lit};
use vf_harness::ext::{BoxFuture, Registry};
use vf_harness::front::web::{AccessToken, guard, router_with_web_dir};
use vf_harness::kernel::model::{Delta, Model, ModelError, ModelRequest, ModelTurn};
use vf_harness::kernel::{KernelConfig, Secret, SessionKernel};
use vf_harness_proto::events::KernelCommand;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct Route<'a> {
    module: &'a str,
    method: &'a str,
    path: &'a str,
    handler: &'a str,
}

#[derive(Clone, Copy)]
enum Mode {
    Always,
    Protected,
    Assets,
}

struct ExpectedRoute {
    route: Route<'static>,
    sample: &'static str,
    mode: Mode,
}

macro_rules! routes {
    ($(($module:literal, $method:literal, $path:literal, $handler:literal, $sample:literal, $mode:ident)),+ $(,)?) => {
        &[$(ExpectedRoute {
            route: Route { module: $module, method: $method, path: $path, handler: $handler },
            sample: $sample,
            mode: Mode::$mode,
        }),+]
    };
}

// List one entry per registered method. Entries for one path use the same sample.
const ROUTES: &[ExpectedRoute] = routes![
    (
        "mod",
        "POST",
        "/auth/logout",
        "logout",
        "/auth/logout",
        Protected
    ),
    (
        "mod",
        "POST",
        "/recovery/sessions/revoke-all",
        "recovery::revoke_sessions",
        "/recovery/sessions/revoke-all",
        Always
    ),
    (
        "mod",
        "POST",
        "/auth/token",
        "login",
        "/auth/token",
        Protected
    ),
    (
        "mod",
        "GET",
        "/recovery",
        "recovery::page",
        "/recovery",
        Always
    ),
    (
        "mod",
        "GET",
        "/recovery/theme.css",
        "recovery::theme",
        "/recovery/theme.css",
        Always
    ),
    (
        "mod",
        "GET",
        "/recovery/diagnostics",
        "recovery::diagnostics",
        "/recovery/diagnostics",
        Always
    ),
    (
        "mod",
        "POST",
        "/recovery/stage-layout/reset",
        "recovery::reset_layout",
        "/recovery/stage-layout/reset",
        Always
    ),
    (
        "mod",
        "POST",
        "/recovery/plugins/disable-all",
        "recovery::disable_plugins",
        "/recovery/plugins/disable-all",
        Always
    ),
    (
        "mod",
        "POST",
        "/v1/sessions",
        "open_session",
        "/v1/sessions",
        Always
    ),
    (
        "mod",
        "GET",
        "/v1/sessions",
        "list_sessions",
        "/v1/sessions",
        Always
    ),
    (
        "mod",
        "PATCH",
        "/v1/sessions/{session}",
        "update_session",
        "/v1/sessions/s",
        Always
    ),
    (
        "mod",
        "GET",
        "/v1/sessions/{session}/tree",
        "session_tree",
        "/v1/sessions/s/tree",
        Always
    ),
    (
        "mod",
        "GET",
        "/v1/sessions/{session}/tree/preview",
        "tree_preview",
        "/v1/sessions/s/tree/preview",
        Always
    ),
    (
        "mod",
        "POST",
        "/v1/sessions/{session}/tree/navigate",
        "navigate_tree",
        "/v1/sessions/s/tree/navigate",
        Always
    ),
    (
        "mod",
        "PUT",
        "/v1/sessions/{session}/nodes/{node}/label",
        "label_node",
        "/v1/sessions/s/nodes/1/label",
        Always
    ),
    (
        "mod",
        "GET",
        "/v1/sessions/{session}/nodes/{node}/raw",
        "node_raw_body",
        "/v1/sessions/s/nodes/1/raw",
        Always
    ),
    (
        "mod",
        "GET",
        "/v1/sessions/{session}/turns/{turn_node_id}",
        "session_turn_detail",
        "/v1/sessions/s/turns/1",
        Always
    ),
    (
        "mod",
        "GET",
        "/v1/sessions/{session}/diff",
        "session_diff",
        "/v1/sessions/s/diff",
        Always
    ),
    (
        "mod",
        "POST",
        "/v1/sessions/{session}/diff/revert-hunk",
        "revert_session_diff",
        "/v1/sessions/s/diff/revert-hunk",
        Always
    ),
    (
        "mod",
        "POST",
        "/v1/sessions/{session}/diff/undo-revert",
        "undo_session_diff_revert",
        "/v1/sessions/s/diff/undo-revert",
        Always
    ),
    (
        "mod",
        "GET",
        "/v1/sessions/{session}/worktree",
        "session_worktree",
        "/v1/sessions/s/worktree",
        Always
    ),
    (
        "mod",
        "DELETE",
        "/v1/sessions/{session}/worktree",
        "remove_session_worktree",
        "/v1/sessions/s/worktree",
        Always
    ),
    (
        "mod",
        "POST",
        "/v1/sessions/{session}/worktree/apply",
        "apply_session_worktree",
        "/v1/sessions/s/worktree/apply",
        Always
    ),
    (
        "mod",
        "POST",
        "/v1/sessions/{session}/jobs/{job_id}/stop",
        "stop_session_job",
        "/v1/sessions/s/jobs/j/stop",
        Always
    ),
    (
        "mod",
        "POST",
        "/v1/sessions/{session}/jobs/stop",
        "stop_all_session_jobs",
        "/v1/sessions/s/jobs/stop",
        Always
    ),
    (
        "mod",
        "POST",
        "/v1/commands",
        "command",
        "/v1/commands",
        Always
    ),
    (
        "mod",
        "GET",
        "/v1/sessions/{session}/branches/{branch}",
        "snapshot",
        "/v1/sessions/s/branches/b",
        Always
    ),
    (
        "mod",
        "GET",
        "/v1/sessions/{session}/branches/{branch}/turns/{turn_node_id}",
        "turn_detail",
        "/v1/sessions/s/branches/b/turns/1",
        Always
    ),
    (
        "mod",
        "GET",
        "/v1/sessions/{session}/branches/{branch}/rollback/preflight",
        "rollback_preflight",
        "/v1/sessions/s/branches/b/rollback/preflight",
        Always
    ),
    (
        "mod",
        "GET",
        "/v1/sessions/{session}/branches/{branch}/rollback/diff",
        "rollback_diff",
        "/v1/sessions/s/branches/b/rollback/diff",
        Always
    ),
    (
        "mod",
        "GET",
        "/v1/sessions/{session}/branches/{branch}/rollback/undo-preflight",
        "rollback_undo_preflight",
        "/v1/sessions/s/branches/b/rollback/undo-preflight",
        Always
    ),
    (
        "mod",
        "GET",
        "/v1/sessions/{session}/branches/{branch}/events",
        "events",
        "/v1/sessions/s/branches/b/events",
        Always
    ),
    (
        "mod",
        "POST",
        "/v1/sessions/{session}/branches/{branch}/context/probe",
        "context_probe",
        "/v1/sessions/s/branches/b/context/probe",
        Always
    ),
    (
        "mod",
        "POST",
        "/v1/sessions/{session}/branches/{branch}/btw",
        "btw",
        "/v1/sessions/s/branches/b/btw",
        Always
    ),
    (
        "mod",
        "GET",
        "/v1/sessions/{session}/branches/{branch}/review",
        "review",
        "/v1/sessions/s/branches/b/review",
        Always
    ),
    (
        "mod",
        "POST",
        "/v1/sessions/{session}/branches/{branch}/review",
        "start_review",
        "/v1/sessions/s/branches/b/review",
        Always
    ),
    (
        "mod",
        "POST",
        "/v1/sessions/{session}/branches/{branch}/review/{review}/cancel",
        "cancel_review",
        "/v1/sessions/s/branches/b/review/r/cancel",
        Always
    ),
    (
        "mod",
        "PATCH",
        "/v1/sessions/{session}/branches/{branch}/review/findings/{finding}",
        "update_review_finding",
        "/v1/sessions/s/branches/b/review/findings/f",
        Always
    ),
    ("mod", "GET", "/v1/search", "search", "/v1/search", Always),
    (
        "mod",
        "GET",
        "/v1/fs/dirs",
        "list_fs_dirs",
        "/v1/fs/dirs",
        Always
    ),
    (
        "mod",
        "POST",
        "/v1/sessions/{session}/permissions",
        "set_permissions",
        "/v1/sessions/s/permissions",
        Always
    ),
    (
        "mod",
        "GET",
        "/v1/sessions/{session}/files",
        "session_files",
        "/v1/sessions/s/files",
        Always
    ),
    (
        "mod",
        "GET",
        "/v1/sessions/{session}/skills",
        "session_skills",
        "/v1/sessions/s/skills",
        Always
    ),
    ("mod", "GET", "/v1/settings", "settings", "/v1/settings", Always),
    ("mod", "POST", "/v1/settings", "update_settings", "/v1/settings", Always),
    (
        "mod",
        "GET",
        "/v1/plugins/events",
        "global_plugin_events",
        "/v1/plugins/events",
        Always
    ),
    (
        "mod",
        "GET",
        "/v1/plugins/{plugin}/view-state",
        "global_plugin_view_state",
        "/v1/plugins/p/view-state",
        Always
    ),
    (
        "mod",
        "GET",
        "/v1/plugins/{plugin}/receipts",
        "global_plugin_receipts",
        "/v1/plugins/p/receipts?with_attachments=true",
        Always
    ),
    (
        "mod",
        "POST",
        "/v1/plugins/{plugin}/ui-call",
        "global_plugin_ui_call",
        "/v1/plugins/p/ui-call",
        Always
    ),
    ("mod", "POST", "/v1/plugins/{plugin}/tasks", "submit_plugin_task", "/v1/plugins/p/tasks", Always),
    ("mod", "POST", "/v1/plugins/{plugin}/tasks/{task_id}/cancel", "cancel_plugin_task", "/v1/plugins/p/tasks/t/cancel", Always),
    (
        "mod",
        "POST",
        "/v1/plugins/{plugin}/reload",
        "reload_global_plugin",
        "/v1/plugins/p/reload",
        Always
    ),
    (
        "mod",
        "GET",
        "/v1/sessions/{session}/plugins/{plugin}/view-state",
        "plugin_view_state",
        "/v1/sessions/s/plugins/p/view-state",
        Always
    ),
    (
        "mod",
        "GET",
        "/v1/sessions/{session}/plugins/{plugin}/receipts",
        "plugin_view_receipts",
        "/v1/sessions/s/plugins/p/receipts?limit=64",
        Always
    ),
    (
        "mod",
        "POST",
        "/v1/sessions/{session}/plugins/{plugin}/ui-call",
        "plugin_ui_call",
        "/v1/sessions/s/plugins/p/ui-call",
        Always
    ),
    (
        "mod",
        "DELETE",
        "/v1/sessions/{session}/approvals/{id}",
        "revoke_session_rule",
        "/v1/sessions/s/approvals/r",
        Always
    ),
    (
        "mod",
        "POST",
        "/v1/sessions/{session}/approvals/{id}/restore",
        "restore_session_rule",
        "/v1/sessions/s/approvals/r/restore",
        Always
    ),
    ("mod", "GET", "/v1/models", "list_models", "/v1/models", Always),
    (
        "mod",
        "POST",
        "/v1/models/{id}/warm",
        "warm_model",
        "/v1/models/m/warm",
        Always
    ),
    (
        "mod",
        "POST",
        "/v1/models/{id}/evict",
        "evict_model",
        "/v1/models/m/evict",
        Always
    ),
    ("mod", "POST", "/v1/teams", "create_team", "/v1/teams", Always),
    (
        "mod",
        "GET",
        "/v1/teams/{team}",
        "team_snapshot",
        "/v1/teams/1",
        Always
    ),
    (
        "mod",
        "GET",
        "/v1/teams/{team}/events",
        "team_events",
        "/v1/teams/1/events",
        Always
    ),
    (
        "mod",
        "POST",
        "/v1/teams/{team}/members/{session}/retire",
        "retire_team_member",
        "/v1/teams/1/members/s/retire",
        Always
    ),
    (
        "mod",
        "GET",
        "/v1/teams/{team}/members/{session}/patch",
        "team_member_patch",
        "/v1/teams/1/members/s/patch",
        Always
    ),
    (
        "mod",
        "POST",
        "/v1/teams/{team}/members/{session}/apply-patch",
        "apply_team_member_patch",
        "/v1/teams/1/members/s/apply-patch",
        Always
    ),
    ("mod", "POST", "/blob", "put_blob", "/blob", Always),
    (
        "mod",
        "GET",
        "/blob/{hash}",
        "get_blob",
        "/blob/hash",
        Always
    ),
    (
        "surface",
        "GET",
        "/plugins/{id}/surfaces/{*path}",
        "entry",
        "/plugins/p/surfaces/panel.html",
        Always
    ),
    (
        "surface",
        "GET",
        "/surfaces/{session}/{ticket}/{id}/{*path}",
        "asset",
        "/surfaces/s/t/p/panel.html",
        Always
    ),
    ("assets", "GET", "/", "index", "/", Assets),
    (
        "assets",
        "GET",
        "/index.html",
        "index",
        "/index.html",
        Assets
    ),
    ("assets", "GET", "/boot.js", "boot_js", "/boot.js", Assets),
    (
        "assets",
        "GET",
        "/assets/{name}",
        "asset",
        "/assets/theme-tokens.json",
        Assets
    ),
    (
        "assets",
        "GET",
        "/pkg/{name}",
        "pkg",
        "/pkg/vf_web.js",
        Assets
    ),
];

fn path_name(expr: &Expr) -> String {
    let Expr::Path(path) = expr else {
        panic!("expected a direct path");
    };
    assert!(path.qself.is_none() && path.path.leading_colon.is_none());
    path.path
        .segments
        .iter()
        .map(|part| {
            assert!(part.arguments.is_empty());
            part.ident.to_string()
        })
        .collect::<Vec<_>>()
        .join("::")
}

fn literal(expr: &Expr) -> String {
    let Expr::Lit(expr) = expr else {
        panic!("expected a route string literal");
    };
    let Lit::Str(value) = &expr.lit else {
        panic!("expected a route string literal");
    };
    value.value()
}

struct RouteScan<'a> {
    module: &'a str,
    asset_route: &'a str,
    routes: Vec<(String, String, String, String)>,
    merges: Vec<String>,
}

impl RouteScan<'_> {
    fn scan_methods(&mut self, path: &str, method: &Expr) {
        let (name, args) = match method {
            Expr::Call(call) => (path_name(&call.func), &call.args),
            Expr::MethodCall(call) => {
                self.scan_methods(path, &call.receiver);
                if call.method == "layer" {
                    assert_eq!(call.args.len(), 1, "expected one layer on {path}");
                    return;
                }
                (call.method.to_string(), &call.args)
            }
            _ => panic!("expected a direct method router on {path}"),
        };
        assert!(
            matches!(name.as_str(), "get" | "post" | "put" | "delete" | "patch"),
            "unknown method {name} on {path}"
        );
        assert_eq!(args.len(), 1, "expected one handler for {name} on {path}");
        self.routes.push((
            self.module.to_owned(),
            name.to_uppercase(),
            path.to_owned(),
            path_name(args.first().unwrap()),
        ));
    }
}

impl<'ast> Visit<'ast> for RouteScan<'_> {
    fn visit_expr_method_call(&mut self, expr: &'ast ExprMethodCall) {
        match expr.method.to_string().as_str() {
            "route" => {
                let args: Vec<_> = expr.args.iter().collect();
                let [path, method] = args.as_slice() else {
                    panic!("invalid route arguments");
                };
                let path = if self.module == "surface"
                    && matches!(path, Expr::Path(_))
                    && path_name(path) == "ASSET_ROUTE"
                {
                    self.asset_route.to_owned()
                } else {
                    literal(path)
                };
                self.scan_methods(&path, method);
            }
            "merge" => {
                assert_eq!(self.module, "mod", "unexpected router merge");
                assert_eq!(expr.args.len(), 1);
                let merge = match expr.args.first().unwrap() {
                    Expr::Call(call) if call.args.is_empty() => path_name(&call.func),
                    Expr::MethodCall(state)
                        if state.method == "with_state" && state.args.len() == 1 =>
                    {
                        let Expr::MethodCall(route) = state.receiver.as_ref() else {
                            panic!("expected the login router");
                        };
                        assert_eq!(route.method, "route");
                        let Expr::Call(source) = route.receiver.as_ref() else {
                            panic!("expected Router::new for the login router");
                        };
                        assert_eq!(path_name(&source.func), "Router::new");
                        assert!(source.args.is_empty());
                        assert_eq!(literal(route.args.first().unwrap()), "/auth/token");
                        "/auth/token".to_owned()
                    }
                    _ => panic!("unregistered router merge"),
                };
                self.merges.push(merge);
            }
            "nest"
            | "nest_service"
            | "route_service"
            | "fallback"
            | "fallback_service"
            | "method_not_allowed_fallback" => {
                panic!("unregistered router construction: {}", expr.method)
            }
            _ => {}
        }
        visit::visit_expr_method_call(self, expr);
    }
}

#[test]
fn route_scan_reads_chained_and_separate_methods_on_one_path() {
    let source = syn::parse_file(
        r#"fn routes() {
            Router::new()
                .route("/example/{id}", get(read).post(create).layer(limit))
                .route("/example/{id}", patch(update));
        }"#,
    )
    .unwrap();
    let mut scan = RouteScan {
        module: "fixture",
        asset_route: "",
        routes: Vec::new(),
        merges: Vec::new(),
    };
    scan.visit_file(&source);
    let mut methods: Vec<_> = scan
        .routes
        .iter()
        .map(|(module, method, path, handler)| {
            (
                module.as_str(),
                method.as_str(),
                path.as_str(),
                handler.as_str(),
            )
        })
        .collect();
    methods.sort_unstable();
    assert_eq!(
        methods,
        [
            ("fixture", "GET", "/example/{id}", "read"),
            ("fixture", "PATCH", "/example/{id}", "update"),
            ("fixture", "POST", "/example/{id}", "create"),
        ]
    );
}

fn web_sources(dir: &Path, modules: &mut Vec<(String, syn::File)>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            web_sources(&path, modules);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            let module = path.file_stem().unwrap().to_str().unwrap().to_owned();
            modules.push((
                module,
                syn::parse_file(&std::fs::read_to_string(path).unwrap()).unwrap(),
            ));
        }
    }
}

#[test]
fn web_router_declarations_match_the_contract_in_both_directions() {
    let mut modules = Vec::new();
    web_sources(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("src/front/web"),
        &mut modules,
    );
    let surface = &modules
        .iter()
        .find(|(name, _)| name == "surface")
        .unwrap()
        .1;
    let asset_route = surface
        .items
        .iter()
        .find_map(|item| match item {
            syn::Item::Const(item) if item.ident == "ASSET_ROUTE" => Some(literal(&item.expr)),
            _ => None,
        })
        .expect("surface route constant");
    let mut actual = BTreeSet::new();
    let mut keys = BTreeSet::new();
    let mut merges = Vec::new();
    for (module, file) in modules {
        let mut scan = RouteScan {
            module: &module,
            asset_route: &asset_route,
            routes: Vec::new(),
            merges: Vec::new(),
        };
        scan.visit_file(&file);
        for (module, method, path, handler) in scan.routes {
            assert!(
                keys.insert((method.clone(), path.clone())),
                "duplicate {method} {path}"
            );
            actual.insert((module, method, path, handler));
        }
        merges.extend(scan.merges);
    }
    merges.sort();
    assert_eq!(
        merges,
        [
            "/auth/token",
            "assets::routes",
            "surface::routes"
        ]
    );
    let expected: BTreeSet<_> = ROUTES
        .iter()
        .map(|entry| {
            let Route {
                module,
                method,
                path,
                handler,
            } = entry.route;
            (
                module.to_owned(),
                method.to_owned(),
                path.to_owned(),
                handler.to_owned(),
            )
        })
        .collect();
    assert_eq!(expected.len(), ROUTES.len(), "duplicate contract entry");
    assert_eq!(
        actual,
        expected,
        "missing: {:?}; extra: {:?}",
        expected.difference(&actual).collect::<Vec<_>>(),
        actual.difference(&expected).collect::<Vec<_>>()
    );
}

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
        panic!("route checks do not run a model")
    }
}

const TOKEN: &str = "route-contract-test";

async fn check_allowed_methods(
    listener: tokio::net::TcpListener,
    app: Router,
    routes: &[ExpectedRoute],
    protected: bool,
    with_assets: bool,
) {
    let mut paths = BTreeMap::new();
    for entry in routes {
        let (sample, methods) = paths
            .entry(entry.route.path)
            .or_insert_with(|| (entry.sample, BTreeSet::new()));
        assert_eq!(
            *sample, entry.sample,
            "different samples for {}",
            entry.route.path
        );
        let enabled = match entry.mode {
            Mode::Always => true,
            Mode::Protected => protected,
            Mode::Assets => with_assets,
        };
        if enabled {
            methods.insert(entry.route.method);
            if entry.route.method == "GET" {
                methods.insert("HEAD");
            }
        }
    }

    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let client = reqwest::Client::new();
    // The scanned Axum method constructors cannot register this extension method.
    let unregistered = Method::from_bytes(b"VF-CONTRACT-PROBE").unwrap();
    for (sample, expected) in paths
        .into_values()
        .chain([("/v1/unregistered", BTreeSet::new())])
    {
        let response = client
            .request(unregistered.clone(), format!("http://{addr}{sample}"))
            .bearer_auth(TOKEN)
            .send()
            .await
            .unwrap();
        let context = format!("{sample} (protected={protected}, assets={with_assets})");
        if expected.is_empty() {
            assert_eq!(response.status(), StatusCode::NOT_FOUND, "{context}");
            continue;
        }
        assert_eq!(
            response.status(),
            StatusCode::METHOD_NOT_ALLOWED,
            "{context}"
        );
        let allow: BTreeSet<_> = response.headers()[header::ALLOW]
            .to_str()
            .unwrap()
            .split(',')
            .map(str::trim)
            .collect();
        assert_eq!(allow, expected, "{context}");
    }
    server.abort();
}

#[tokio::test]
async fn configured_routes_report_their_allowed_methods() {
    let store = tempfile::tempdir().unwrap();
    let assets = tempfile::tempdir().unwrap();
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: store.path().to_path_buf(),
        registry: Arc::new(Registry::new(Vec::new())),
        model: Arc::new(UnusedModel),
        streams: None,
        log_poll: None,
    })
    .unwrap();
    for (protected, with_assets) in [(true, true), (true, false), (false, true), (false, false)] {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let token = protected.then(|| AccessToken::new(Secret::new(TOKEN.to_owned())).unwrap());
        let app = guard(
            router_with_web_dir(
                kernel.clone(),
                with_assets.then(|| assets.path().to_path_buf()),
            ),
            addr,
            token,
        )
        .unwrap();
        check_allowed_methods(listener, app, ROUTES, protected, with_assets).await;
    }
}

#[tokio::test]
async fn shared_path_reports_the_union_of_enabled_methods() {
    use axum::routing::{get, patch};

    const FIXTURE_ROUTES: &[ExpectedRoute] = routes![
        (
            "fixture",
            "GET",
            "/example/{id}",
            "read",
            "/example/1",
            Always
        ),
        (
            "fixture",
            "POST",
            "/example/{id}",
            "create",
            "/example/1",
            Always
        ),
        (
            "fixture",
            "PATCH",
            "/example/{id}",
            "update",
            "/example/1",
            Protected
        ),
    ];
    for protected in [true, false] {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mut app = Router::new().route("/example/{id}", get(|| async {}).post(|| async {}));
        if protected {
            app = app.route("/example/{id}", patch(|| async {}));
        }
        check_allowed_methods(listener, app, FIXTURE_ROUTES, protected, false).await;
    }
}

fn command_variant(command: &KernelCommand) -> &'static str {
    match command {
        KernelCommand::RunPluginTool { .. } => "RunPluginTool",
        KernelCommand::Prompt { .. } => "Prompt",
        KernelCommand::Steer { .. } => "Steer",
        KernelCommand::Cancel { .. } => "Cancel",
        KernelCommand::SetConfig { .. } => "SetConfig",
        KernelCommand::Resolve { .. } => "Resolve",
        KernelCommand::AnswerUser { .. } => "AnswerUser",
        KernelCommand::SelectModel { .. } => "SelectModel",
        KernelCommand::Compact { .. } => "Compact",
        KernelCommand::Fork { .. } => "Fork",
        KernelCommand::MoveHead { .. } => "MoveHead",
        KernelCommand::SetStageLayout { .. } => "SetStageLayout",
        KernelCommand::FileRollback { .. } => "FileRollback",
        KernelCommand::Action { .. } => "Action",
        KernelCommand::CreateTeam { .. } => "CreateTeam",
        KernelCommand::Post { .. } => "Post",
        KernelCommand::StopMembers { .. } => "StopMembers",
        KernelCommand::SetExternalInbox { .. } => "SetExternalInbox",
        KernelCommand::CopyPath { .. } => "CopyPath",
        KernelCommand::KeepBtw { .. } => "KeepBtw",
        KernelCommand::LabelNode { .. } => "LabelNode",
    }
}

#[test]
fn command_examples_cover_every_kernel_variant_and_wire_name() {
    let addr = json!({"session": "s", "branch": "main"});
    let examples = [
        (
            "RunPluginTool",
            "run_plugin_tool",
            json!({"addr": addr, "op": "image", "plugin": "studio", "tool": "generate", "args": {"prompt":"fixture"}, "summary":"Generate image"}),
        ),
        (
            "Prompt",
            "prompt",
            json!({"addr": addr, "op": "p", "content": [{"type": "text", "text": "hi"}], "expected_head": null, "turn_key": null}),
        ),
        (
            "Steer",
            "steer",
            json!({"addr": addr, "op": "st", "turn_key": "turn", "content": []}),
        ),
        ("Cancel", "cancel", json!({"addr": addr})),
        (
            "SetConfig",
            "set_config",
            json!({"addr": addr, "op": "cf", "key": "model", "value": "sample"}),
        ),
        (
            "Resolve",
            "resolve",
            json!({"approval": {"call_node_id": 1, "fingerprint": "fp"}, "decision": "deny"}),
        ),
        (
            "AnswerUser",
            "answer_user",
            json!({"addr": addr, "op": "au", "call_node_id": 4, "fingerprint": "fp", "selected": ["a"], "custom_text": "and b", "skipped": false}),
        ),
        (
            "SelectModel",
            "select_model",
            json!({"addr": addr, "op": "sm", "expected_head": 3, "model": "org/alternate", "effort": "high"}),
        ),
        ("Compact", "compact", json!({"addr": addr, "op": "cp"})),
        (
            "Fork",
            "fork",
            json!({"addr": addr, "op": "f", "at": 1, "name": "copy"}),
        ),
        (
            "MoveHead",
            "move_head",
            json!({"addr": addr, "op": "m", "to": 1, "expected_rev": 2}),
        ),
        (
            "SetStageLayout",
            "set_stage_layout",
            json!({"addr": addr, "op": "l", "layout": {"source": "builtin", "template_id": "focused"}}),
        ),
        (
            "FileRollback",
            "file_rollback",
            json!({"addr": addr, "op": "r", "plan_id": "plan", "plan_fp": "fp", "choices": []}),
        ),
        (
            "Action",
            "action",
            json!({"addr": addr, "op": "a", "instance": "host", "view_revision": 2, "action_id": "toggle_plugin_disabled", "input": {"plugin_id": "missing", "disabled": true}}),
        ),
        (
            "CreateTeam",
            "create_team",
            json!({"op": "t", "workspace": "/work", "preset": "workspace_write", "brief": "plan"}),
        ),
        (
            "Post",
            "post",
            json!({"op": "po", "team": 1, "targets": ["lead"], "body": "go on", "reply_to": null, "needs_reply": false}),
        ),
        (
            "StopMembers",
            "stop_members",
            json!({"team": 1, "targets": [{"session": "member", "run": 3, "epoch": 1}]}),
        ),
        (
            "SetExternalInbox",
            "set_external_inbox",
            json!({"team": 1, "enabled": false}),
        ),
        (
            "CopyPath",
            "copy_path",
            json!({"addr": addr, "op": "copy", "node": 3, "cwd": "/elsewhere"}),
        ),
        (
            "KeepBtw",
            "keep_btw",
            json!({"addr": addr, "op": "keep", "anchor_head": 4, "name": "aside", "question": "why?", "answer": "because"}),
        ),
        (
            "LabelNode",
            "label_node",
            json!({"session_uid": "s", "op": "label", "node_id": 4, "label": "checkpoint"}),
        ),
    ];
    let mut covered = BTreeSet::new();
    let mut wire_names = BTreeSet::new();
    for (variant, wire, mut input) in examples {
        input["type"] = json!(wire);
        let command: KernelCommand = serde_json::from_value(input.clone()).unwrap();
        assert_eq!(command_variant(&command), variant);
        assert_eq!(serde_json::to_value(&command).unwrap(), input);
        assert!(
            covered.insert(variant.to_owned()),
            "duplicate variant {variant}"
        );
        assert!(wire_names.insert(wire), "duplicate wire name {wire}");
    }
    let protocol = syn::parse_file(include_str!("../../vf-harness-proto/src/events.rs")).unwrap();
    let declared: BTreeSet<_> = protocol
        .items
        .into_iter()
        .find_map(|item| match item {
            syn::Item::Enum(item) if item.ident == "KernelCommand" => Some(
                item.variants
                    .into_iter()
                    .map(|variant| variant.ident.to_string())
                    .collect(),
            ),
            _ => None,
        })
        .expect("KernelCommand enum");
    assert_eq!(covered, declared);
}

#[tokio::test]
async fn context_probe_route_forwards_projection_and_degrades_gently() {
    use std::sync::Mutex;

    use axum::extract::State;
    use axum::response::{IntoResponse, Json};
    use axum::routing::post;
    use serde_json::Value;
    use vf_harness::builtin::llm::AdapterModel;
    use vf_harness::kernel::HostInjection;
    use vf_harness_proto::tree::OpId;

    #[derive(Clone)]
    struct MockProbeState {
        reply: Arc<Mutex<(StatusCode, Value)>>,
        seen: Arc<Mutex<Vec<Value>>>,
    }

    async fn mock_probe(
        State(state): State<MockProbeState>,
        Json(body): Json<Value>,
    ) -> impl IntoResponse {
        state.seen.lock().unwrap().push(body);
        let (status, payload) = state.reply.lock().unwrap().clone();
        (status, Json(payload))
    }

    let mock_state = MockProbeState {
        reply: Arc::new(Mutex::new((
            StatusCode::OK,
            json!({
                "status": "estimated",
                "input_tokens": 4200,
                "reusable_tokens": 3072
            }),
        ))),
        seen: Arc::new(Mutex::new(Vec::new())),
    };
    let mock_app = Router::new()
        .route("/vf/v1/cache/probe", post(mock_probe))
        .with_state(mock_state.clone());
    let mock_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = mock_listener.local_addr().unwrap();
    let mock_server = tokio::spawn(async move { axum::serve(mock_listener, mock_app).await.unwrap() });

    let store = tempfile::tempdir().unwrap();
    let workspace = store.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let adapter = AdapterModel::new(
        AdapterModel::protocol("responses").unwrap(),
        format!("http://{mock_addr}/v1"),
        vec!["org/model".to_owned()],
        Secret::new("upstream-key".to_owned()),
        reqwest::Client::new(),
    )
    .unwrap();
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: store.path().join("data"),
        registry: Arc::new(Registry::new(Vec::new())),
        model: Arc::new(adapter),
        streams: None,
        log_poll: None,
    })
    .unwrap();
    let addr = kernel
        .open(
            workspace,
            HostInjection {
                caller_env: None,
                system_prompt: Some("You are concise.".to_owned()),
                contributions: Vec::new(),
            },
        )
        .await
        .unwrap();
    kernel
        .dispatch(KernelCommand::SetConfig {
            addr: addr.clone(),
            op: OpId("cfg-1".to_owned()),
            key: "context".to_owned(),
            value: json!({ "ratio": 50 }),
        })
        .await
        .unwrap();
    let before = kernel.snapshot(&addr).unwrap();
    let first_node = before.nodes.first().unwrap().id;
    let head = before.head.unwrap();

    let web_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let web_addr = web_listener.local_addr().unwrap();
    let token = AccessToken::new(Secret::new(TOKEN.to_owned())).unwrap();
    let web_app = guard(router_with_web_dir(kernel.clone(), None), web_addr, Some(token)).unwrap();
    let web_server = tokio::spawn(async move { axum::serve(web_listener, web_app).await.unwrap() });

    let client = reqwest::Client::new();
    let url = format!(
        "http://{web_addr}/v1/sessions/{}/branches/{}/context/probe",
        addr.session, addr.branch
    );
    let post_json = |payload: Value| {
        client
            .post(&url)
            .bearer_auth(TOKEN)
            .header(header::CONTENT_TYPE, "application/json")
            .body(payload.to_string())
    };
    let read_json = |resp: reqwest::Response| async move {
        let bytes = resp.bytes().await.unwrap();
        serde_json::from_slice::<Value>(&bytes).unwrap()
    };

    // Unauthenticated probes are rejected by the existing bearer guard.
    let unauth = client
        .post(&url)
        .header(header::CONTENT_TYPE, "application/json")
        .body("{}")
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

    // Unknown body fields are rejected with 400.
    let bad = post_json(json!({ "unknown": true })).send().await.unwrap();
    assert_eq!(bad.status(), StatusCode::BAD_REQUEST);

    // A node outside the branch path is rejected with 404.
    let missing = post_json(json!({ "head": 999_999 })).send().await.unwrap();
    assert_eq!(missing.status(), StatusCode::NOT_FOUND);

    // Estimated probe forwards the exact Responses request and tags branch version metadata.
    let resp = post_json(json!({})).send().await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers()[header::CACHE_CONTROL], "no-store");
    let body = read_json(resp).await;
    assert_eq!(
        body,
        json!({
            "status": "estimated",
            "input_tokens": 4200,
            "reusable_tokens": 3072,
            "head_node_id": head,
            "branch_rev": before.rev,
            "model": "org/model",
        })
    );
    let recorded = mock_state.seen.lock().unwrap().last().cloned().unwrap();
    assert_eq!(recorded["api"], "responses");
    assert_eq!(recorded["request"]["model"], "org/model");

    // Handoff preview clears tools and appends the handoff instruction.
    let resp = post_json(json!({ "head": first_node, "handoff": true }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = read_json(resp).await;
    assert_eq!(body["head_node_id"], first_node);
    assert_eq!(body["branch_rev"], before.rev);
    let handoff_req = mock_state.seen.lock().unwrap().last().cloned().unwrap();
    assert!(
        handoff_req["request"].to_string().contains("## Do not redo"),
        "expected handoff instruction in probe payload: {handoff_req}"
    );

    // Disabled and unknown responses pass through cleanly with null unknown counts.
    for (upstream, expected_status, expected_in, expected_reuse) in [
        (
            (
                StatusCode::OK,
                json!({ "status": "disabled", "input_tokens": 1200, "reusable_tokens": 0 }),
            ),
            "disabled",
            json!(1200),
            json!(0),
        ),
        (
            (
                StatusCode::OK,
                json!({ "status": "unknown", "input_tokens": null, "reusable_tokens": null }),
            ),
            "unknown",
            Value::Null,
            Value::Null,
        ),
        (
            (StatusCode::NOT_FOUND, json!({ "error": "not found" })),
            "unknown",
            Value::Null,
            Value::Null,
        ),
        (
            (StatusCode::METHOD_NOT_ALLOWED, json!({ "error": "no" })),
            "unknown",
            Value::Null,
            Value::Null,
        ),
    ] {
        *mock_state.reply.lock().unwrap() = upstream;
        let resp = client
            .post(&url)
            .bearer_auth(TOKEN)
            .body("")
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = read_json(resp).await;
        assert_eq!(
            body,
            json!({
                "status": expected_status,
                "input_tokens": expected_in,
                "reusable_tokens": expected_reuse,
                "head_node_id": head,
                "branch_rev": before.rev,
                "model": "org/model",
            })
        );
    }

    // Probing never mutates the session or branch state.
    let after = kernel.snapshot(&addr).unwrap();
    assert_eq!(
        (after.head, after.rev, after.last_seq, after.nodes.len()),
        (before.head, before.rev, before.last_seq, before.nodes.len())
    );

    web_server.abort();
    mock_server.abort();
}
