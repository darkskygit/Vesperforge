use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Trust and precedence tier of an extension provider.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Origin {
    Core = 0,
    UserGlobal = 1,
    Project = 2,
    Session = 3,
}

/// Deterministic composition law for an extension point.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Law {
    Chain,
    Tighten,
    FirstWins,
    Collect,
    Exclusive,
}

/// Failure handling policy when an extension provider errors or times out.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OnFail {
    Skip,
    Block,
    Fallback,
}

/// Guard decision emitted by declarative rules and two-stage tool gates.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolDecision {
    Allow = 0,
    AskHuman = 1,
    Deny = 2,
}

/// OS sandbox access mode ordered strictly from most restrictive to least restrictive.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SandboxMode {
    ReadOnly = 0,
    WorkspaceWrite = 1,
    DangerFullAccess = 2,
}

impl SandboxMode {
    /// Returns the stricter of `self` and `other`.
    pub fn tighten(self, other: Self) -> Self {
        self.min(other)
    }
}

/// Core-owned OS sandbox policy that overlays may tighten but never relax.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxPolicy {
    pub mode: SandboxMode,
    #[serde(default)]
    pub workspace_root: Option<String>,
    #[serde(default)]
    pub additional_writable_roots: Vec<String>,
    #[serde(default)]
    pub denied_read_paths: Vec<String>,
    #[serde(default)]
    pub allow_network: bool,
}

impl SandboxPolicy {
    /// Creates a read-only, network-disabled sandbox policy.
    pub fn read_only() -> Self {
        Self {
            mode: SandboxMode::ReadOnly,
            workspace_root: None,
            additional_writable_roots: Vec::new(),
            denied_read_paths: Vec::new(),
            allow_network: false,
        }
    }

    /// Creates a workspace-write, network-disabled sandbox policy rooted at `workspace_root`.
    pub fn workspace_write(workspace_root: impl Into<String>) -> Self {
        Self {
            mode: SandboxMode::WorkspaceWrite,
            workspace_root: Some(workspace_root.into()),
            additional_writable_roots: Vec::new(),
            denied_read_paths: Vec::new(),
            allow_network: false,
        }
    }

    /// Creates an unrestricted policy for explicit user-approved host execution.
    pub fn danger_full_access() -> Self {
        Self {
            mode: SandboxMode::DangerFullAccess,
            workspace_root: None,
            additional_writable_roots: Vec::new(),
            denied_read_paths: Vec::new(),
            allow_network: true,
        }
    }

    /// Monotonically combines `self` with `overlay`, never relaxing access, network,
    /// writable roots, or read denials.
    /// Resolve aliases in the execution namespace before composing writable roots.
    pub fn tighten(&self, overlay: &Self) -> Self {
        let mode = self.mode.tighten(overlay.mode);
        let allow_network = self.allow_network && overlay.allow_network;

        let mut denied: BTreeSet<String> = self.denied_read_paths.iter().cloned().collect();
        denied.extend(overlay.denied_read_paths.iter().cloned());
        let denied_read_paths: Vec<String> = denied.into_iter().collect();

        let (workspace_root, additional_writable_roots) = match mode {
            SandboxMode::ReadOnly => (None, Vec::new()),
            SandboxMode::WorkspaceWrite => {
                let root = tighten_workspace_root(
                    self.mode,
                    &self.workspace_root,
                    overlay.mode,
                    &overlay.workspace_root,
                );
                let extras = if self.mode == SandboxMode::DangerFullAccess {
                    dedup_sorted(&overlay.additional_writable_roots)
                } else if overlay.mode == SandboxMode::DangerFullAccess {
                    dedup_sorted(&self.additional_writable_roots)
                } else {
                    let overlay_set: BTreeSet<&str> = overlay
                        .additional_writable_roots
                        .iter()
                        .map(String::as_str)
                        .collect();
                    let mut kept = BTreeSet::new();
                    for path in &self.additional_writable_roots {
                        if overlay_set.contains(path.as_str()) {
                            kept.insert(path.clone());
                        }
                    }
                    kept.into_iter().collect()
                };
                (root, extras)
            }
            SandboxMode::DangerFullAccess => {
                let root = self
                    .workspace_root
                    .clone()
                    .or_else(|| overlay.workspace_root.clone());
                let overlay_set: BTreeSet<&str> = overlay
                    .additional_writable_roots
                    .iter()
                    .map(String::as_str)
                    .collect();
                let mut kept = BTreeSet::new();
                for path in &self.additional_writable_roots {
                    if overlay_set.contains(path.as_str()) {
                        kept.insert(path.clone());
                    }
                }
                (root, kept.into_iter().collect())
            }
        };

        Self {
            mode,
            workspace_root,
            additional_writable_roots,
            denied_read_paths,
            allow_network,
        }
    }
}

fn dedup_sorted(items: &[String]) -> Vec<String> {
    let set: BTreeSet<String> = items.iter().cloned().collect();
    set.into_iter().collect()
}

fn workspace_components(path: &str) -> Option<Vec<&str>> {
    if !path.starts_with('/') || path.contains(['\0', '\r', '\n']) {
        return None;
    }
    let mut segs = Vec::new();
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            ".." => return None,
            other => segs.push(other),
        }
    }
    Some(segs)
}

fn tighten_workspace_root(
    base_mode: SandboxMode,
    base_root: &Option<String>,
    overlay_mode: SandboxMode,
    overlay_root: &Option<String>,
) -> Option<String> {
    if base_mode == SandboxMode::DangerFullAccess {
        return overlay_root.clone();
    }
    if overlay_mode == SandboxMode::DangerFullAccess {
        return base_root.clone();
    }
    match (base_root, overlay_root) {
        (Some(a), Some(b)) => {
            let segs_a = workspace_components(a)?;
            let segs_b = workspace_components(b)?;
            if segs_a.starts_with(&segs_b) {
                Some(a.clone())
            } else if segs_b.starts_with(&segs_a) {
                Some(b.clone())
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Declarative guard rule evaluated in-kernel with the bounded expression engine.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct L0Rule {
    pub id: String,
    #[serde(default)]
    pub point: String,
    #[serde(default)]
    pub tool: Option<String>,
    pub when: String,
    pub decision: ToolDecision,
    #[serde(default)]
    pub reason: Option<String>,
    #[serde(default)]
    pub order: i32,
}

/// Capabilities explicitly requested by a plugin manifest.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PluginCapabilities {
    pub commands: Vec<String>,
    pub tools: Vec<PluginTool>,
    pub points: Vec<String>,
    pub slots: Vec<String>,
    pub state: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service: Option<ServiceSpec>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub network: Option<NetworkSpec>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub docs: Option<DocsSpec>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub records: Option<RecordsSpec>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tasks: Vec<String>,
    pub sandbox: Option<SandboxMode>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PluginToolClass {
    Read,
    Write,
    Actuate,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum PluginTool {
    Name(String),
    Classified {
        name: String,
        class: PluginToolClass,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        costly: bool,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        confirm: bool,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        ui_only: bool,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        confirm_domains: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        parameters: Option<Value>,
    },
}

impl PluginTool {
    pub fn name(&self) -> &str { self.parts().0 }
    pub fn class(&self) -> PluginToolClass { self.parts().1 }
    pub fn confirm_domains(&self) -> &[String] { self.parts().2 }

    pub fn ui_only(&self) -> bool { matches!(self, Self::Classified { ui_only: true, .. }) }

    pub fn costly(&self) -> bool { matches!(self, Self::Classified { costly: true, .. }) }
    pub fn confirm(&self) -> bool { matches!(self, Self::Classified { confirm: true, .. }) }

    pub fn presentation(&self) -> (Option<&str>, Option<&Value>) {
        match self {
            Self::Name(_) => (None, None),
            Self::Classified { description, parameters, .. } => (description.as_deref(), parameters.as_ref()),
        }
    }

    fn parts(&self) -> (&str, PluginToolClass, &[String]) {
        match self {
            Self::Name(name) => (name, PluginToolClass::Write, &[]),
            Self::Classified { name, class, confirm_domains, .. } => (name, *class, confirm_domains),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ServiceSpec {
    pub autostart: bool,
    pub health_interval_ms: u64,
    pub graceful_stop_ms: u64,
}

impl Default for ServiceSpec {
    fn default() -> Self {
        Self { autostart: false, health_interval_ms: 15_000, graceful_stop_ms: 3_000 }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct NetworkSpec {
    pub endpoints: Vec<String>,
    pub tls: bool,
    pub raw_sockets: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DocsSpec {
    pub user: Vec<String>,
    pub workspace: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RecordsSpec {
    pub streams: Vec<String>,
    pub max_mb: u64,
    pub retention_days: u64,
}

impl Default for RecordsSpec {
    fn default() -> Self {
        Self { streams: Vec::new(), max_mb: 64, retention_days: 30 }
    }
}

/// Execution carrier declaration for an external or declarative plugin.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PluginRunner {
    Declarative,
    JsWorker {
        #[serde(default, skip_serializing_if = "String::is_empty")]
        entry: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        entries: Vec<String>,
    },
    Command { argv: Vec<String> },
}

/// Parsed plugin manifest describing capabilities, carrier, guard rules, and views.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginManifest {
    pub id: String,
    pub version: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub origin: Option<Origin>,
    #[serde(default)]
    pub runner: Option<PluginRunner>,
    #[serde(default)]
    pub capabilities: PluginCapabilities,
    #[serde(default)]
    pub rules: Vec<L0Rule>,
    #[serde(default)]
    pub views: Vec<String>,
}

/// JSON-RPC 2.0 request identifier. It keeps the peer's exact JSON type and value so a reply
/// echoes `7` as `7` and `"7"` as `"7"`, in both directions.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RpcId {
    Num(serde_json::Number),
    Str(String),
}

/// Single stdio JSON-RPC 2.0 request or notification frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RpcRequest {
    pub jsonrpc: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<RpcId>,
    pub method: String,
    #[serde(default)]
    pub params: Value,
}

impl RpcRequest {
    /// Builds a JSON-RPC 2.0 request frame with an identifier.
    pub fn new(id: RpcId, method: impl Into<String>, params: Value) -> Self {
        Self {
            jsonrpc: "2.0".to_owned(),
            id: Some(id),
            method: method.into(),
            params,
        }
    }

    /// Builds a JSON-RPC 2.0 notification frame without an identifier.
    pub fn notification(method: impl Into<String>, params: Value) -> Self {
        Self {
            jsonrpc: "2.0".to_owned(),
            id: None,
            method: method.into(),
            params,
        }
    }
}

/// JSON-RPC 2.0 error object.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RpcError {
    pub code: i64,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

/// Single stdio JSON-RPC 2.0 response frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RpcResponse {
    pub jsonrpc: String,
    #[serde(default)]
    pub id: Option<RpcId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<RpcError>,
}

impl RpcResponse {
    /// Builds a successful JSON-RPC 2.0 response frame.
    pub fn ok(id: Option<RpcId>, result: Value) -> Self {
        Self {
            jsonrpc: "2.0".to_owned(),
            id,
            result: Some(result),
            error: None,
        }
    }

    /// Builds an error JSON-RPC 2.0 response frame.
    pub fn err(id: Option<RpcId>, error: RpcError) -> Self {
        Self {
            jsonrpc: "2.0".to_owned(),
            id,
            result: None,
            error: Some(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn must<T, E: std::fmt::Display>(res: Result<T, E>) -> T {
        match res {
            Ok(val) => val,
            Err(err) => panic!("unexpected error: {err}"),
        }
    }

    #[test]
    fn sandbox_tighten_never_relaxes() {
        let user_ws = SandboxPolicy {
            mode: SandboxMode::WorkspaceWrite,
            workspace_root: Some("/repo".to_owned()),
            additional_writable_roots: vec!["/tmp/a".to_owned(), "/tmp/b".to_owned()],
            denied_read_paths: vec!["~/.ssh".to_owned()],
            allow_network: false,
        };
        let relaxing_project = SandboxPolicy {
            mode: SandboxMode::DangerFullAccess,
            workspace_root: Some("/etc".to_owned()),
            additional_writable_roots: vec!["/".to_owned()],
            denied_read_paths: vec!["~/.aws".to_owned()],
            allow_network: true,
        };

        let merged = user_ws.tighten(&relaxing_project);
        assert_eq!(merged.mode, SandboxMode::WorkspaceWrite);
        assert_eq!(merged.workspace_root.as_deref(), Some("/repo"));
        assert!(!merged.allow_network);
        assert_eq!(
            merged.additional_writable_roots,
            vec!["/tmp/a".to_owned(), "/tmp/b".to_owned()]
        );
        assert_eq!(
            merged.denied_read_paths,
            vec!["~/.aws".to_owned(), "~/.ssh".to_owned()]
        );

        let stricter_project = SandboxPolicy {
            mode: SandboxMode::WorkspaceWrite,
            workspace_root: Some("/other".to_owned()),
            additional_writable_roots: vec!["/tmp/b".to_owned(), "/tmp/c".to_owned()],
            denied_read_paths: vec!["~/.gnupg".to_owned()],
            allow_network: true,
        };
        let narrowed = user_ws.tighten(&stricter_project);
        assert_eq!(narrowed.mode, SandboxMode::WorkspaceWrite);
        assert_eq!(narrowed.workspace_root, None);
        assert_eq!(
            narrowed.additional_writable_roots,
            vec!["/tmp/b".to_owned()]
        );
        assert_eq!(
            narrowed.denied_read_paths,
            vec!["~/.gnupg".to_owned(), "~/.ssh".to_owned()]
        );

        let sub_project = SandboxPolicy::workspace_write("/repo/crates/sub");
        let narrowed_sub = user_ws.tighten(&sub_project);
        assert_eq!(
            narrowed_sub.workspace_root.as_deref(),
            Some("/repo/crates/sub")
        );

        let wider_project = SandboxPolicy::workspace_write("/repo");
        assert_eq!(
            sub_project
                .tighten(&wider_project)
                .workspace_root
                .as_deref(),
            Some("/repo/crates/sub")
        );

        let ws_no_root = SandboxPolicy {
            mode: SandboxMode::WorkspaceWrite,
            workspace_root: None,
            additional_writable_roots: Vec::new(),
            denied_read_paths: Vec::new(),
            allow_network: false,
        };
        assert_eq!(ws_no_root.tighten(&user_ws).workspace_root, None);
        assert_eq!(user_ws.tighten(&ws_no_root).workspace_root, None);
        assert_eq!(
            SandboxPolicy::danger_full_access()
                .tighten(&user_ws)
                .workspace_root
                .as_deref(),
            Some("/repo")
        );

        let ro = SandboxPolicy::read_only();
        let after_full = ro.tighten(&SandboxPolicy::danger_full_access());
        assert_eq!(after_full.mode, SandboxMode::ReadOnly);
        assert!(!after_full.allow_network);
        assert!(after_full.workspace_root.is_none());
        assert!(after_full.additional_writable_roots.is_empty());

        let full_then_ro = SandboxPolicy::danger_full_access().tighten(&ro);
        assert_eq!(full_then_ro.mode, SandboxMode::ReadOnly);
        assert!(!full_then_ro.allow_network);
        assert!(full_then_ro.additional_writable_roots.is_empty());
    }

    #[test]
    fn ext_manifest_and_rpc_roundtrip_json() {
        assert!(Origin::Core < Origin::UserGlobal);
        assert!(Origin::UserGlobal < Origin::Project);
        assert!(Origin::Project < Origin::Session);

        let manifest = PluginManifest {
            id: "repo.check".to_owned(),
            version: "0.1.0".to_owned(),
            description: "Run repository checks".to_owned(),
            origin: Some(Origin::Project),
            runner: Some(PluginRunner::Command {
                argv: vec!["python3".to_owned(), "check.py".to_owned()],
            }),
            capabilities: PluginCapabilities {
                commands: vec!["check".to_owned()],
                points: vec!["tool_guard".to_owned()],
                tools: vec![PluginTool::Name("repo.check".to_owned())],
                slots: vec!["page".to_owned()],
                state: true,
                tasks: Vec::new(),
                sandbox: Some(SandboxMode::ReadOnly),
                ..PluginCapabilities::default()
            },
            rules: vec![L0Rule {
                id: "deny-unverified-commit".to_owned(),
                point: "tool_guard".to_owned(),
                tool: Some("bash".to_owned()),
                when: "contains($doc.cmd, \"git commit\") && !$doc.verified".to_owned(),
                decision: ToolDecision::Deny,
                reason: Some("Verify before committing".to_owned()),
                order: 10,
            }],
            views: vec!["matrix.view.json".to_owned()],
        };
        let manifest_back: PluginManifest = must(serde_json::from_str(&must(
            serde_json::to_string(&manifest),
        )));
        assert_eq!(manifest, manifest_back);

        let req = RpcRequest::new(
            RpcId::Num(7.into()),
            "tool.invoke",
            json!({ "name": "repo.check" }),
        );
        let req_back: RpcRequest = must(serde_json::from_str(&must(serde_json::to_string(&req))));
        assert_eq!(req, req_back);

        let note = RpcRequest::notification("ui.ping", json!({}));
        let note_back: RpcRequest = must(serde_json::from_str(&must(serde_json::to_string(&note))));
        assert_eq!(note, note_back);

        let ws = SandboxPolicy::workspace_write("/repo");
        assert_eq!(
            ws.tighten(&SandboxPolicy::read_only()).mode,
            SandboxMode::ReadOnly
        );

        let resp_ok = RpcResponse::ok(Some(RpcId::Str("a1".to_owned())), json!({ "ok": true }));
        let resp_ok_back: RpcResponse =
            must(serde_json::from_str(&must(serde_json::to_string(&resp_ok))));
        assert_eq!(resp_ok, resp_ok_back);

        let resp_err = RpcResponse::err(
            Some(RpcId::Num(7.into())),
            RpcError {
                code: -32602,
                message: "invalid params".to_owned(),
                data: Some(json!({ "pointer": "/name" })),
            },
        );
        let resp_err_back: RpcResponse = must(serde_json::from_str(&must(serde_json::to_string(
            &resp_err,
        ))));
        assert_eq!(resp_err, resp_err_back);

        for (wire, want) in [
            ("7", RpcId::Num(7.into())),
            ("\"7\"", RpcId::Str("7".to_owned())),
            ("18446744073709551615", RpcId::Num(u64::MAX.into())),
            ("-3", RpcId::Num((-3i64).into())),
        ] {
            let id: RpcId = must(serde_json::from_str(wire));
            assert_eq!(id, want);
            assert_eq!(must(serde_json::to_string(&id)), wire);
        }

        let laws = [
            Law::Chain,
            Law::Tighten,
            Law::FirstWins,
            Law::Collect,
            Law::Exclusive,
        ];
        for law in laws {
            let back: Law = must(serde_json::from_str(&must(serde_json::to_string(&law))));
            assert_eq!(law, back);
        }

        let on_fails = [OnFail::Skip, OnFail::Block, OnFail::Fallback];
        for on_fail in on_fails {
            let back: OnFail = must(serde_json::from_str(&must(serde_json::to_string(&on_fail))));
            assert_eq!(on_fail, back);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DocScope {
    Workspace,
    User,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginDocument {
    pub rev: u64,
    pub value: Value,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Record {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<i64>,
    pub stream: String,
    #[serde(default)]
    pub entity_id: String,
    pub ts_ms: i64,
    pub payload: Value,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordQuery {
    pub stream: String,
    pub entity_id: Option<String>,
    pub since_ms: Option<i64>,
    pub until_ms: Option<i64>,
    pub before_id: Option<i64>,
    pub limit: u32,
}
