//! The exposed web routes and command wire names form a two-way contract.

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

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
        "plugin_data",
        "POST",
        "/v1/sessions/{session}/branches/{branch}/plugins/{id}/data-token",
        "issue",
        "/v1/sessions/s/branches/b/plugins/p/data-token",
        Always
    ),
    (
        "plugin_data",
        "GET",
        "/plugin-data/{token}/{*path}",
        "read",
        "/plugin-data/t/path.json",
        Always
    ),
    (
        "plugin_data",
        "DELETE",
        "/plugin-data/{token}",
        "revoke",
        "/plugin-data/t",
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
                let method = match method {
                    Expr::MethodCall(layer) if layer.method == "layer" && layer.args.len() == 1 => {
                        layer.receiver.as_ref()
                    }
                    method => method,
                };
                let Expr::Call(method) = method else {
                    panic!("route {path} requires one direct method and handler");
                };
                let name = path_name(&method.func);
                assert!(
                    matches!(name.as_str(), "get" | "post" | "delete"),
                    "unknown method {name} on {path}"
                );
                assert_eq!(method.args.len(), 1, "expected one handler on {path}");
                let handler = path_name(method.args.first().unwrap());
                self.routes
                    .push((self.module.to_owned(), name.to_uppercase(), path, handler));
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
            "plugin_data::routes",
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

#[tokio::test]
async fn configured_routes_report_their_allowed_methods() {
    const TOKEN: &str = "route-contract-test";
    let store = tempfile::tempdir().unwrap();
    let assets = tempfile::tempdir().unwrap();
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: store.path().to_path_buf(),
        registry: Arc::new(Registry::new(Vec::new())),
        model: Arc::new(UnusedModel),
    })
    .unwrap();
    for (protected, with_assets) in [(true, true), (false, false)] {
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
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = reqwest::Client::new();
        for entry in ROUTES {
            let response = client
                .patch(format!("http://{addr}{}", entry.sample))
                .bearer_auth(TOKEN)
                .send()
                .await
                .unwrap();
            if !match entry.mode {
                Mode::Always => true,
                Mode::Protected => protected,
                Mode::Assets => with_assets,
            } {
                assert_eq!(response.status(), 404, "{}", entry.sample);
                continue;
            }
            assert_eq!(response.status(), 405, "{}", entry.sample);
            let allow: BTreeSet<_> = response.headers()["allow"]
                .to_str()
                .unwrap()
                .split(',')
                .map(str::trim)
                .collect();
            let mut expected = BTreeSet::from([entry.route.method]);
            if entry.route.method == "GET" {
                expected.insert("HEAD");
            }
            assert_eq!(allow, expected, "{}", entry.sample);
        }
        let response = client
            .patch(format!("http://{addr}/v1/unregistered"))
            .bearer_auth(TOKEN)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 404);
        server.abort();
    }
}

fn command_variant(command: &KernelCommand) -> &'static str {
    match command {
        KernelCommand::Prompt { .. } => "Prompt",
        KernelCommand::Steer { .. } => "Steer",
        KernelCommand::Cancel { .. } => "Cancel",
        KernelCommand::SetConfig { .. } => "SetConfig",
        KernelCommand::Resolve { .. } => "Resolve",
        KernelCommand::Compact { .. } => "Compact",
        KernelCommand::Fork { .. } => "Fork",
        KernelCommand::MoveHead { .. } => "MoveHead",
        KernelCommand::SetStageLayout { .. } => "SetStageLayout",
        KernelCommand::FileRollback { .. } => "FileRollback",
        KernelCommand::Action { .. } => "Action",
    }
}

#[test]
fn command_examples_cover_every_kernel_variant_and_wire_name() {
    let addr = json!({"session": "s", "branch": "main"});
    let examples = [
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
            json!({"addr": addr, "op": "a", "instance": "host", "view_revision": 2, "action_id": "mark_tool_skipped", "input": {"call_node_id": 1}}),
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
