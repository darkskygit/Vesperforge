//! Parse and validate declarative plugin manifests before any provider can run.

use std::collections::BTreeSet;
use std::net::IpAddr;
use std::path::{Component, Path};

use ipnet::IpNet;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;
use vf_harness_proto::expr::{EvalBudget, Expr, parse_expr, validate_template};
use vf_harness_proto::ext::{
    L0Rule, Origin, PluginCapabilities, PluginRunner, PluginTool, PluginToolClass, SandboxMode, ToolDecision,
};
pub use vf_harness_proto::session::{KeyChordSpec, KeybindingSpec, ManifestDiagnostic as Diagnostic};
use vf_harness_proto::view::{PluginView, ViewKind, valid_canvas_entry, check_view_tools, validate_view_title};

use super::decl::{CliTemplateArg, CliTemplateSpec};
use super::hooks::HookPoint;

const MAX_ENTRIES: usize = 64;

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CommandSpec {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub template: Option<String>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SectionSpec {
    pub key: String,
    pub text: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SelfTest {
    Rule {
        point: String,
        input: Value,
        decision: ToolDecision,
        #[serde(default)]
        tool: Option<String>,
    },
    Tool {
        tool: String,
        input: Value,
        content: String,
    },
}

#[derive(Clone, Debug, Serialize)]
pub struct Manifest {
    pub id: String,
    pub title: Option<String>,
    pub version: String,
    pub description: String,
    pub capabilities: PluginCapabilities,
    pub runner: PluginRunner,
    pub rules: Vec<L0Rule>,
    pub commands: Vec<CommandSpec>,
    pub cli_tools: Vec<CliTemplateSpec>,
    pub keybindings: Vec<KeybindingSpec>,
    pub sections: Vec<SectionSpec>,
    pub views: Vec<PluginView>,
    pub self_tests: Vec<SelfTest>,
}

pub(crate) struct ValidatedManifest {
    pub manifest: Manifest,
    pub predicates: Vec<Expr>,
}

const MAX_MANIFEST_BYTES: usize = 256 * 1024;
const MAX_RECORDS: usize = 64;

impl Manifest {
    pub fn parse(src: &str) -> Result<Self, Diagnostic> {
        Ok(ValidatedManifest::parse(src, Origin::Project)?.manifest)
    }

    pub(crate) fn requires_execution_trust(&self) -> bool {
        !self.cli_tools.is_empty()
            || matches!(
                self.runner,
                PluginRunner::Command { .. } | PluginRunner::JsWorker { .. }
            )
    }
}

impl ValidatedManifest {
    pub(crate) fn parse(src: &str, origin: Origin) -> Result<Self, Diagnostic> {
        if src.len() > MAX_MANIFEST_BYTES {
            return Err(Diagnostic::new("", "manifest exceeds its size limit"));
        }
        let mut root = Table::new(
            toml::from_str(src).map_err(|err| Diagnostic::new("", err))?,
            String::new(),
        );
        let id: String = root.required("id")?;
        check_name("/id", &id)?;
        let title: Option<String> = root.optional("title")?;
        if let Some(title) = &title {
            validate_view_title(title, false).map_err(|code| Diagnostic::new("/title", code))?;
        }
        let version: String = root.required("version")?;
        if version.trim().is_empty() {
            return Err(Diagnostic::new("/version", "version must be nonempty"));
        }
        if root.fields.contains_key("levels") {
            return Err(Diagnostic::new("/levels", "use a [capabilities] table"));
        }
        let mut capabilities = match root.fields.remove("capabilities") {
            None => PluginCapabilities::default(),
            Some(toml::Value::Table(fields)) => {
                let mut table = Table::new(fields, "/capabilities".into());
                if table.fields.contains_key("levels") {
                    return Err(Diagnostic::new(
                        "/capabilities/levels",
                        "declare each capability directly under [capabilities]",
                    ));
                }
                let capabilities = PluginCapabilities {
                    commands: table.list("commands", decode_name)?,
                    tools: table.list("tools", decode_tool)?,
                    points: table.list("points", decode_name)?,
                    slots: table.list("slots", |value, pointer| decode(value, &pointer))?,
                    state: table.optional("state")?.unwrap_or_default(),
                    service: table.optional("service")?,
                    network: table.optional("network")?,
                    docs: table.optional("docs")?,
                    records: table.optional("records")?,
                    tasks: table.list("tasks", |value, pointer| {
                        let name: String = decode(value, &pointer)?;
                        if name != "vf.image" {
                            return Err(Diagnostic::new(pointer, "unknown backend task"));
                        }
                        Ok(name)
                    })?,
                    sandbox: table.optional("sandbox")?,
                };
                table.finish()?;
                capabilities
            }
            Some(_) => {
                return Err(Diagnostic::new(
                    "/capabilities",
                    "expected a [capabilities] table",
                ));
            }
        };

        let argv: Option<Vec<String>> = root.optional("run")?;
        let entry: Option<String> = root.optional("entry")?;
        let entries: Option<Vec<String>> = root.optional("entries")?;
        if let Some(service) = root.optional("service")? {
            if capabilities.service.replace(service).is_some() {
                return Err(Diagnostic::new("/service", "declare the service once"));
            }
        }
        for (i, tool) in capabilities.tools.iter().enumerate() {
            let (description, parameters) = tool.presentation();
            let object_schema = |schema: &Value| schema["type"] == "object";
            if capabilities.service.is_some() {
                if description.is_none_or(|text| text.trim().is_empty()) || !parameters.is_some_and(object_schema) {
                    return Err(Diagnostic::new("/capabilities/tools",
                        "service plugin tools require a description and an object parameters schema"));
                }
            } else if parameters.is_some_and(|schema| !object_schema(schema)) {
                return Err(Diagnostic::new(format!("/capabilities/tools/{i}/parameters"), "expected an object schema"));
            }
        }
        if !capabilities.tasks.is_empty()
            && (argv.is_none() && entry.is_none() && entries.is_none() || capabilities.tools.is_empty())
        {
            return Err(Diagnostic::new("/capabilities/tasks", "backend tasks require a process tool"));
        }
        let runner = match (argv, entry, entries) {
            (Some(_), Some(_), _) => {
                return Err(Diagnostic::new("/entry", "run and entry are exclusive"));
            }
            (Some(_), _, Some(_)) => {
                return Err(Diagnostic::new("/entries", "run and entries are exclusive"));
            }
            (None, Some(_), Some(_)) => {
                return Err(Diagnostic::new("/entries", "entry and entries are exclusive"));
            }
            (Some(argv), None, None) => {
                let program = argv
                    .first()
                    .ok_or_else(|| Diagnostic::new("/run/0", "missing executable"))?;
                check_entry("/run/0", program)?;
                for (i, arg) in argv.iter().enumerate().skip(1) {
                    if arg.contains('\0') {
                        return Err(Diagnostic::new(
                            format!("/run/{i}"),
                            "argument contains NUL",
                        ));
                    }
                }
                PluginRunner::Command { argv }
            }
            (None, Some(entry), None) => {
                check_entry("/entry", &entry)?;
                PluginRunner::JsWorker { entry, entries: Vec::new() }
            }
            (None, None, Some(entries)) => {
                if entries.is_empty() {
                    return Err(Diagnostic::new("/entries", "entries must be nonempty"));
                }
                if entries.len() > MAX_ENTRIES {
                    return Err(Diagnostic::new("/entries", "too many entries"));
                }
                let mut seen = BTreeSet::new();
                for (i, path) in entries.iter().enumerate() {
                    check_entry(&format!("/entries/{i}"), path)?;
                    if !seen.insert(path.as_str()) {
                        return Err(Diagnostic::new(format!("/entries/{i}"), "duplicate entry"));
                    }
                }
                PluginRunner::JsWorker { entry: String::new(), entries }
            }
            (None, None, None) => PluginRunner::Declarative,
        };

        let mut predicates = Vec::new();
        let rules = root.list("rule", |value, pointer| {
            let mut rule = Table::new(decode(value, &pointer)?, pointer.clone());
            let point: String = rule.required("point")?;
            if !is_guard_point(&point) {
                return Err(Diagnostic::new(
                    format!("{pointer}/point"),
                    "unknown guard point",
                ));
            }
            if !capabilities.points.contains(&point) {
                return Err(Diagnostic::new(
                    format!("{pointer}/point"),
                    "guard point is missing from capabilities.points",
                ));
            }
            let when: String = rule.required("when")?;
            predicates.push(
                parse_expr(&when, &EvalBudget::default())
                    .map_err(|err| Diagnostic::new(format!("{pointer}/when"), err))?,
            );
            let entry = L0Rule {
                id: rule.optional("id")?.unwrap_or_else(|| pointer.clone()),
                point,
                tool: rule.optional("tool")?,
                when,
                decision: rule.required("decision")?,
                reason: rule.optional("reason")?,
                order: rule.optional("order")?.unwrap_or_default(),
            };
            rule.finish()?;
            Ok(entry)
        })?;
        let commands = root.list("command", |value, pointer| {
            let mut command = Table::new(decode(value, &pointer)?, pointer.clone());
            let name: String = command.required("name")?;
            check_name(&format!("{pointer}/name"), &name)?;
            if !capabilities.commands.contains(&name) {
                return Err(Diagnostic::new(
                    format!("{pointer}/name"),
                    "command is missing from capabilities.commands",
                ));
            }
            let spec = CommandSpec {
                name,
                description: command.optional("description")?.unwrap_or_default(),
                template: command.optional("template")?,
            };
            if let Some(template) = &spec.template {
                validate_template(template, &EvalBudget::default())
                    .map_err(|err| Diagnostic::new(format!("{pointer}/template"), err))?;
            }
            command.finish()?;
            Ok(spec)
        })?;
        let cli_tools = root.list("cli_tool", |value, pointer| {
            let mut tool = Table::new(decode(value, &pointer)?, pointer.clone());
            let name: String = tool.required("name")?;
            check_name(&format!("{pointer}/name"), &name)?;
            if !capabilities.tools.iter().any(|tool| tool.name() == name) {
                return Err(Diagnostic::new(
                    format!("{pointer}/name"),
                    "tool is missing from capabilities.tools",
                ));
            }
            let description = tool.required("description")?;
            let argv: Vec<toml::Value> = tool.required("argv")?;
            let argv = argv
                .into_iter()
                .enumerate()
                .map(|(index, value)| decode_cli_arg(value, format!("{pointer}/argv/{index}")))
                .collect::<Result<_, _>>()?;
            let spec = CliTemplateSpec {
                name,
                description,
                argv,
            };
            tool.finish()?;
            spec.validate(&pointer)?;
            Ok(spec)
        })?;
        let mut chords = BTreeSet::new();
        let keybindings = root.list("keybinding", |value, pointer| {
            let mut binding = Table::new(decode(value, &pointer)?, pointer.clone());
            let chord: String = binding.required("chord")?;
            let chord_pointer = format!("{pointer}/chord");
            let chord = parse_chord(&chord_pointer, &chord)?;
            if chord.mod_primary && !chord.ctrl && !chord.alt && !chord.shift && chord.key == "," {
                return Err(Diagnostic::new(chord_pointer, "shortcut is reserved for Settings"));
            }
            if !chords.insert(chord.clone()) {
                return Err(Diagnostic::new(chord_pointer, "duplicate chord"));
            }
            let command: String = binding.required("command")?;
            let declared = commands
                .iter()
                .find(|entry| entry.name.eq_ignore_ascii_case(&command))
                .ok_or_else(|| {
                    Diagnostic::new(format!("{pointer}/command"), "unknown plugin command")
                })?;
            binding.finish()?;
            Ok(KeybindingSpec {
                chord,
                command: declared.name.clone(),
            })
        })?;
        let sections = root.list("section", |value, pointer| {
            let mut section = Table::new(decode(value, &pointer)?, pointer.clone());
            let key: String = section.required("key")?;
            check_name(&format!("{pointer}/key"), &key)?;
            let spec = SectionSpec {
                key,
                text: section.required("text")?,
            };
            section.finish()?;
            Ok(spec)
        })?;
        if origin == Origin::Project && capabilities.docs.as_ref().is_some_and(|docs| !docs.user.is_empty()) {
            let diagnostic = if matches!(runner, PluginRunner::Declarative) {
                Diagnostic::new("/capabilities/docs", "capability requires run or entry")
            } else {
                Diagnostic::new("/capabilities/docs/user", "user documents require a global plugin")
            };
            return Err(diagnostic);
        }
        let views = root.list("view", |value, pointer| {
            let mut fields = Table::new(decode(value, &pointer)?, pointer.clone());
            let view = PluginView {
                id: fields.required("id")?, title: fields.required("title")?,
                kind: fields.optional("kind")?.unwrap_or_default(),
                param: fields.optional("param")?, data: fields.optional("data")?.unwrap_or_default(),
                spec: fields.optional("spec")?, entrypoint: fields.optional("entrypoint")?,
            };
            fields.finish()?;
            check_name(&format!("{pointer}/id"), &view.id)?;
            validate_view_title(&view.title, view.param.is_some())
                .map_err(|code| Diagnostic::new(format!("{pointer}/title"), code))?;
            if let Some(param) = &view.param {
                check_name(&format!("{pointer}/param"), param)?;
            }
            if !capabilities.slots.iter().any(|slot| slot == "page") {
                return Err(Diagnostic::new(format!("{pointer}/id"), "view requires the page slot"));
            }
            for (key, source) in &view.data {
                check_name(&format!("{pointer}/data"), key)?;
                let valid = matches!(source.as_str(), "receipts" | "receipts.media" | "tasks")
                    || ["state.", "records."].iter().any(|prefix|
                        source.strip_prefix(prefix).is_some_and(|name| !name.is_empty()))
                    || source.strip_prefix("docs.workspace.").is_some_and(|name|
                        origin == Origin::Project && !name.is_empty())
                    || source.strip_prefix("docs.user.").is_some_and(|name|
                        origin == Origin::UserGlobal && capabilities.docs.as_ref().is_some_and(|docs|
                            docs.user.iter().any(|collection| collection == name)));
                if !valid {
                    return Err(Diagnostic::new(format!("{pointer}/data/{key}"), "invalid data source for this plugin scope"));
                }
            }
            match (view.kind, &view.spec, &view.entrypoint) {
                (ViewKind::Spec, Some(spec), None) => {
                    let tool = |name: &str| capabilities.tools.iter().find(|tool| tool.name() == name);
                    check_view_tools(spec, |name| tool(name).is_some_and(|entry| entry.costly()),
                        |name| tool(name).is_some_and(|entry| entry.costly() && !entry.confirm()),
                        |name| tool(name).is_some_and(|entry| entry.class() == vf_harness_proto::ext::PluginToolClass::Read
                            && !entry.costly() && !entry.confirm()))
                        .map_err(|err| Diagnostic::new(format!("{pointer}/spec{}", err.pointer), err))?;
                }
                (ViewKind::Canvas, None, Some(entry)) if valid_canvas_entry(entry) => {}
                (ViewKind::Canvas, _, _) => return Err(Diagnostic::new(format!("{pointer}/entrypoint"), "expected a canvas entry under surfaces/ ending in .html")),
                (ViewKind::Spec, _, _) => return Err(Diagnostic::new(format!("{pointer}/spec"), "expected a page spec without a canvas entry")),
            }
            Ok(view)
        })?;
        let self_tests = root.list("self_test", |value, pointer| decode(value, &pointer))?;
        let description = root.optional("description")?.unwrap_or_default();
        root.finish()?;
        check_unique("rule", "id", rules.iter().map(|rule| rule.id.as_str()))?;
        let command_names: Vec<String> = commands
            .iter()
            .map(|spec| spec.name.to_ascii_lowercase())
            .collect();
        check_unique("command", "name", command_names.iter().map(String::as_str))?;
        check_unique(
            "cli_tool",
            "name",
            cli_tools.iter().map(|spec| spec.name.as_str()),
        )?;
        check_unique(
            "section",
            "key",
            sections.iter().map(|spec| spec.key.as_str()),
        )?;
        check_unique("view", "id", views.iter().map(|spec| spec.id.as_str()))?;
        for (field, names) in [
            ("commands", &capabilities.commands),
            ("points", &capabilities.points),
            ("slots", &capabilities.slots),
            ("tasks", &capabilities.tasks),
        ] {
            check_unique("capabilities", field, names.iter().map(String::as_str))?;
        }
        check_unique("capabilities", "tools", capabilities.tools.iter().map(PluginTool::name))?;
        for (index, name) in capabilities.commands.iter().enumerate() {
            if !commands.iter().any(|spec| &spec.name == name) {
                return Err(Diagnostic::new(
                    format!("/capabilities/commands/{index}"),
                    "missing command declaration",
                ));
            }
        }
        for (index, slot) in capabilities.slots.iter().enumerate() {
            if slot != "page" || views.is_empty() {
                return Err(Diagnostic::new(
                    format!("/capabilities/slots/{index}"),
                    "expected page with a declared view",
                ));
            }
        }
        validate_carrier(&runner, &capabilities, &cli_tools, &rules)?;
        if matches!(&runner, PluginRunner::JsWorker { .. })
            && capabilities
                .sandbox
                .is_some_and(|mode| mode != SandboxMode::ReadOnly)
        {
            return Err(Diagnostic::new(
                "/capabilities/sandbox",
                "JavaScript workers only support read-only sandboxes",
            ));
        }
        Ok(Self {
            manifest: Manifest {
                id,
                title,
                version,
                description,
                capabilities,
                runner,
                rules,
                commands,
                cli_tools,
                keybindings,
                sections,
                views,
                self_tests,
            },
            predicates,
        })
    }
}

fn decode_tool(value: toml::Value, pointer: String) -> Result<PluginTool, Diagnostic> {
    let tool: PluginTool = decode(value, &pointer)?;
    check_name(&pointer, tool.name())?;
    let domains = tool.confirm_domains();
    if !domains.is_empty() && tool.class() != PluginToolClass::Actuate {
        return Err(Diagnostic::new(&pointer, "only actuate tools can declare confirmation domains"));
    }
    for domain in domains {
        check_name(&format!("{pointer}/confirm_domains"), domain)?;
    }
    Ok(tool)
}

#[derive(Debug, Eq, PartialEq)]
pub(crate) enum EndpointHost {
    Ip(IpNet),
    Domain(String),
    Wildcard(String),
}

pub(crate) fn endpoint(value: &str) -> Option<(EndpointHost, u16)> {
    let (host, port) = value.rsplit_once(':')?;
    let port = port.parse::<u16>().ok().filter(|port| *port != 0)?;
    let host = host.strip_prefix('[').and_then(|host| host.strip_suffix(']')).unwrap_or(host);
    let ip = host.parse::<IpAddr>().ok().map(|ip| IpNet::from(ip.to_canonical()));
    if let Some(net) = ip.or_else(|| host.parse::<IpNet>().ok()) {
        if blocked_ip(net.network()) || blocked_ip(net.addr()) || net.prefix_len() == 0 {
            return None;
        }
        if net.prefix_len() < net.max_prefix_len()
            && ["0.0.0.0", "127.0.0.0", "169.254.0.0", "224.0.0.0", "255.255.255.255",
                "::1", "fe80::", "ff00::", "fd00:ec2::254"]
                .into_iter().any(|ip| {
                    let ip = ip.parse::<IpAddr>().expect("reserved address");
                    net.contains(&ip) || matches!(ip, IpAddr::V4(v4) if net.contains(&IpAddr::V6(v4.to_ipv6_mapped())))
                })
        {
            return None;
        }
        return Some((EndpointHost::Ip(net), port));
    }
    let (domain, wildcard) = host.strip_prefix("*.").map_or((host, false), |domain| (domain, true));
    if domain.len() > 253 || (wildcard && !domain.contains('.')) || !domain.split('.').all(|label| {
        !label.is_empty() && label.len() <= 63 && !label.starts_with('-') && !label.ends_with('-')
            && label.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-')
    }) {
        return None;
    }
    if !matches!(url::Host::parse(domain), Ok(url::Host::Domain(_))) {
        return None;
    }
    let domain = domain.to_ascii_lowercase();
    Some((if wildcard { EndpointHost::Wildcard(domain) } else { EndpointHost::Domain(domain) }, port))
}

pub(crate) fn blocked_ip(ip: IpAddr) -> bool {
    match ip.to_canonical() {
        IpAddr::V4(ip) => ip.octets()[0] == 0 || ip.is_link_local() || ip.is_broadcast() || ip.is_multicast(),
        IpAddr::V6(ip) => ip.is_unspecified() || ip.is_unicast_link_local() || ip.is_multicast()
            || ip == "fd00:ec2::254".parse::<std::net::Ipv6Addr>().expect("metadata address"),
    }
}

fn validate_service(runner: &PluginRunner, caps: &PluginCapabilities) -> Result<(), Diagnostic> {
    if let Some(service) = caps.service
        && (matches!(runner, PluginRunner::Declarative)
            || !(1_000..=300_000).contains(&service.health_interval_ms)
            || !(100..=5_000).contains(&service.graceful_stop_ms))
    {
        return Err(Diagnostic::new("/service", "expected an executable and valid service intervals"));
    }
    if let Some(network) = &caps.network {
        if network.raw_sockets && !matches!(runner, PluginRunner::Command { .. }) {
            return Err(Diagnostic::new("/capabilities/network/raw_sockets", "raw sockets require a native command"));
        }
        if network.endpoints.len() > 32 || (network.endpoints.is_empty() && !network.raw_sockets) {
            return Err(Diagnostic::new("/capabilities/network/endpoints", "expected 1 to 32 endpoints for brokered network access"));
        }
        for (index, target) in network.endpoints.iter().enumerate() {
            if endpoint(target).is_none() {
                return Err(Diagnostic::new(format!("/capabilities/network/endpoints/{index}"), "invalid network endpoint"));
            }
        }
    }
    if let Some(docs) = &caps.docs {
        for (scope, collections) in [("user", &docs.user), ("workspace", &docs.workspace)] {
            for collection in collections {
                check_name(&format!("/capabilities/docs/{scope}"), collection)?;
            }
        }
    }
    if let Some(records) = &caps.records {
        if records.streams.is_empty() || !(1..=64).contains(&records.max_mb)
            || !(1..=90).contains(&records.retention_days)
        {
            return Err(Diagnostic::new("/capabilities/records", "expected streams and valid record quotas"));
        }
        for stream in &records.streams {
            if stream.starts_with("_host.") {
                return Err(Diagnostic::new("/capabilities/records/streams", "reserved stream prefix"));
            }
            check_name("/capabilities/records/streams", stream)?;
        }
    }
    Ok(())
}

fn validate_carrier(
    runner: &PluginRunner,
    capabilities: &PluginCapabilities,
    cli_tools: &[CliTemplateSpec],
    rules: &[L0Rule],
) -> Result<(), Diagnostic> {
    if !cli_tools.is_empty() && !matches!(runner, PluginRunner::Declarative) {
        return Err(Diagnostic::new(
            "/cli_tool",
            "CLI tools cannot use run, entry or a service",
        ));
    }
    validate_service(runner, capabilities)?;
    let process = matches!(
        runner,
        PluginRunner::Command { .. } | PluginRunner::JsWorker { .. }
    );
    if !process {
        for (declared, name) in [
            (capabilities.network.is_some(), "network"),
            (capabilities.docs.is_some(), "docs"),
            (capabilities.records.is_some(), "records"),
        ] {
            if declared {
                return Err(Diagnostic::new(format!("/capabilities/{name}"), "capability requires run or entry"));
            }
        }
        for (index, tool) in capabilities.tools.iter().enumerate() {
            if !cli_tools.iter().any(|spec| spec.name == tool.name()) {
                return Err(Diagnostic::new(
                    format!("/capabilities/tools/{index}"),
                    "tool requires a CLI declaration, run, entry or entries",
                ));
            }
        }
        if capabilities.state {
            return Err(Diagnostic::new(
                "/capabilities/state",
                "plugin state requires run, entry or entries",
            ));
        }
    }
    for (index, point) in capabilities.points.iter().enumerate() {
        let pointer = format!("/capabilities/points/{index}");
        if !is_guard_point(point) && HookPoint::parse(point).is_none() && point != "driver" {
            return Err(Diagnostic::new(pointer, "unknown extension point"));
        }
        if !process && !rules.iter().any(|rule| &rule.point == point) {
            return Err(Diagnostic::new(pointer, "point requires a rule, run, entry or entries"));
        }
    }
    Ok(())
}

fn parse_chord(pointer: &str, value: &str) -> Result<KeyChordSpec, Diagnostic> {
    let mut chord = KeyChordSpec::default();
    let mut parts = value.split('+').peekable();
    while let Some(part) = parts.next() {
        if parts.peek().is_none() {
            chord.key = match part {
                "Esc" | "Escape" => "Escape".into(),
                "Up" | "ArrowUp" => "ArrowUp".into(),
                "Down" | "ArrowDown" => "ArrowDown".into(),
                "Enter" | "Tab" | "ArrowLeft" | "ArrowRight" | "Home" | "End" | "PageUp"
                | "PageDown" => part.into(),
                key if key.len() == 1 && key.as_bytes()[0].is_ascii_graphic() => {
                    key.to_ascii_lowercase()
                }
                _ => return Err(Diagnostic::new(pointer, "unknown shortcut key")),
            };
            break;
        }
        let modifier = match part {
            "Mod" => &mut chord.mod_primary,
            "Ctrl" => &mut chord.ctrl,
            "Alt" => &mut chord.alt,
            "Shift" => &mut chord.shift,
            _ => return Err(Diagnostic::new(pointer, "unknown shortcut modifier")),
        };
        if std::mem::replace(modifier, true) {
            return Err(Diagnostic::new(pointer, "duplicate shortcut modifier"));
        }
    }
    Ok(chord)
}

pub(crate) fn is_guard_point(point: &str) -> bool {
    matches!(point, "pre_tool" | "tool_guard")
}

fn check_entry(pointer: &str, value: &str) -> Result<(), Diagnostic> {
    let mut components = Path::new(value).components().peekable();
    if components.peek() == Some(&Component::CurDir) {
        components.next();
    }
    if value.contains(['\0', '\n', '\r'])
        || components.peek().is_none()
        || components.any(|component| !matches!(component, Component::Normal(_)))
    {
        return Err(Diagnostic::new(
            pointer,
            "expected a file within the plugin directory",
        ));
    }
    Ok(())
}

fn check_name(pointer: &str, value: &str) -> Result<(), Diagnostic> {
    if value.is_empty()
        || value.len() > 128
        || !value
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"_.-".contains(&c))
    {
        return Err(Diagnostic::new(
            pointer,
            "expected a name made of letters, digits, dots, underscores or hyphens",
        ));
    }
    Ok(())
}

fn check_unique<'a>(
    list: &str,
    field: &str,
    values: impl Iterator<Item = &'a str>,
) -> Result<(), Diagnostic> {
    let mut seen = BTreeSet::new();
    for (index, value) in values.enumerate() {
        if value.is_empty() || !seen.insert(value) {
            return Err(Diagnostic::new(
                if list == "capabilities" {
                    format!("/{list}/{field}/{index}")
                } else {
                    format!("/{list}/{index}/{field}")
                },
                "expected a nonempty unique name",
            ));
        }
    }
    Ok(())
}

fn decode<T: DeserializeOwned>(value: toml::Value, path: &str) -> Result<T, Diagnostic> {
    value.try_into().map_err(|err| Diagnostic::new(path, err))
}

fn decode_name(value: toml::Value, pointer: String) -> Result<String, Diagnostic> {
    let s: String = decode(value, &pointer)?;
    check_name(&pointer, &s)?;
    Ok(s)
}

fn decode_cli_arg(value: toml::Value, pointer: String) -> Result<CliTemplateArg, Diagnostic> {
    match value {
        toml::Value::String(value) => Ok(CliTemplateArg::Literal(value)),
        toml::Value::Table(fields) => {
            let mut parameter = Table::new(fields, pointer);
            let param = parameter.required("param")?;
            parameter.finish()?;
            Ok(CliTemplateArg::Parameter { param })
        }
        _ => Err(Diagnostic::new(
            pointer,
            "expected a string or parameter table",
        )),
    }
}

struct Table {
    fields: toml::Table,
    path: String,
}

impl Table {
    fn new(fields: toml::Table, path: String) -> Self {
        Self { fields, path }
    }

    fn optional<T: DeserializeOwned>(&mut self, name: &str) -> Result<Option<T>, Diagnostic> {
        self.fields
            .remove(name)
            .map(|value| decode(value, &format!("{}/{name}", self.path)))
            .transpose()
    }

    fn required<T: DeserializeOwned>(&mut self, name: &str) -> Result<T, Diagnostic> {
        self.optional(name)?.ok_or_else(|| {
            Diagnostic::new(format!("{}/{name}", self.path), "missing required field")
        })
    }

    fn list<T>(
        &mut self,
        name: &str,
        mut read: impl FnMut(toml::Value, String) -> Result<T, Diagnostic>,
    ) -> Result<Vec<T>, Diagnostic> {
        let values: Vec<toml::Value> = self.optional(name)?.unwrap_or_default();
        if values.len() > MAX_RECORDS {
            return Err(Diagnostic::new(
                format!("{}/{name}", self.path),
                "too many entries",
            ));
        }
        values
            .into_iter()
            .enumerate()
            .map(|(i, value)| read(value, format!("{}/{name}/{i}", self.path)))
            .collect()
    }

    fn finish(self) -> Result<(), Diagnostic> {
        if let Some(name) = self.fields.keys().next() {
            let name = name.replace('~', "~0").replace('/', "~1");
            return Err(Diagnostic::new(
                format!("{}/{name}", self.path),
                "unknown field",
            ));
        }
        Ok(())
    }
}

#[test]
fn collection_and_picker_require_read_tools_without_confirmation() {
    let manifest = r#"
id = "catalog"
version = "1"
run = ["./worker"]
[capabilities]
slots = ["page"]
tools = [{ name = "lookup", description = "Read rows", parameters = { type = "object" }, class = "read" }]
[[view]]
id = "catalog"
title = "Catalog"
[[view.spec.sections]]
kind = "section"
children = [{ kind = "list", query = { tool = "lookup" }, template = { kind = "item", title = '{$item.name}' } }]
"#;
    let picker = manifest.replace("kind = \"list\"", "kind = \"picker\"").replace(
        "template = { kind = \"item\", title = '{$item.name}' }",
        "selected_label = \"Choose\", on_select = { kind = \"set_local\", key = \"chosen\" }",
    );
    for spec in [manifest, picker.as_str()] {
        assert!(Manifest::parse(spec).is_ok());
        for tool in ["class = \"write\"", "class = \"read\", costly = true", "class = \"read\", confirm = true"] {
            assert_eq!(Manifest::parse(&spec.replace("class = \"read\"", tool)).err().unwrap().pointer,
                "/view/0/spec/sections/0/children/0/query/tool", "{tool}");
        }
    }
}
