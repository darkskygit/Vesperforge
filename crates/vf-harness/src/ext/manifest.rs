//! Parse and validate declarative plugin manifests before any provider can run.

use std::collections::BTreeSet;
use std::fmt;
use std::path::{Component, Path};

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;
use vf_harness_proto::expr::{EvalBudget, Expr, parse_expr, validate_template};
use vf_harness_proto::ext::{L0Rule, PluginCapabilities, PluginRunner, SandboxMode, ToolDecision};
use vf_harness_proto::view::{PluginView, ViewSlot, ViewSpec, validate_view_spec, validate_view_title};

use super::decl::{CliTemplateArg, CliTemplateSpec};
use super::hooks::HookPoint;

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct Diagnostic {
    pub pointer: String,
    pub message: String,
}

impl Diagnostic {
    pub(crate) fn new(pointer: impl Into<String>, message: impl fmt::Display) -> Self {
        Self {
            pointer: pointer.into(),
            message: message.to_string(),
        }
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.pointer, self.message)
    }
}

impl std::error::Error for Diagnostic {}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CommandSpec {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub template: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct KeybindingSpec {
    pub chord: KeyChordSpec,
    pub command: String,
}

#[derive(Clone, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Serialize)]
pub struct KeyChordSpec {
    pub mod_primary: bool,
    pub ctrl: bool,
    pub alt: bool,
    pub shift: bool,
    pub key: String,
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
        Ok(ValidatedManifest::parse(src)?.manifest)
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
    pub(crate) fn parse(src: &str) -> Result<Self, Diagnostic> {
        if src.len() > MAX_MANIFEST_BYTES {
            return Err(Diagnostic::new("", "manifest exceeds its size limit"));
        }
        let mut root = Table::new(
            toml::from_str(src).map_err(|err| Diagnostic::new("", err))?,
            String::new(),
        );
        let id: String = root.required("id")?;
        check_name("/id", &id)?;
        let version: String = root.required("version")?;
        if version.trim().is_empty() {
            return Err(Diagnostic::new("/version", "version must be nonempty"));
        }
        if root.fields.contains_key("levels") {
            return Err(Diagnostic::new("/levels", "use a [capabilities] table"));
        }
        let capabilities = match root.fields.remove("capabilities") {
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
                    tools: table.list("tools", decode_name)?,
                    points: table.list("points", decode_name)?,
                    slots: table.list("slots", |value, pointer| decode(value, &pointer))?,
                    state: table.optional("state")?.unwrap_or_default(),
                    uses_services: table.list("uses_services", |value, pointer| decode(value, &pointer))?,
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
        let uses: Option<String> = root.optional("uses")?;
        if !capabilities.tasks.is_empty() && (argv.is_none() && entry.is_none() || capabilities.tools.is_empty()) {
            return Err(Diagnostic::new("/capabilities/tasks", "backend tasks require a process tool"));
        }
        let service = match capabilities.uses_services.as_slice() {
            [] if uses.is_none() => None,
            [service] if uses.as_ref().is_none_or(|uses| uses == service) => {
                validate_service_ref(service)?;
                Some(service.clone())
            }
            _ => {
                return Err(Diagnostic::new(
                    "/capabilities/uses_services",
                    "expected one declared service matching uses",
                ));
            }
        };
        if service.is_some() && (argv.is_some() || entry.is_some()) {
            return Err(Diagnostic::new("/uses", "services cannot use run or entry"));
        }
        let runner = match (argv, entry) {
            (Some(_), Some(_)) => {
                return Err(Diagnostic::new("/entry", "run and entry are exclusive"));
            }
            (Some(argv), None) => {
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
            (None, Some(entry)) => {
                check_entry("/entry", &entry)?;
                PluginRunner::JsWorker { entry }
            }
            (None, None) => match service {
                Some(uses) => PluginRunner::ServiceRef { uses },
                None => PluginRunner::Declarative,
            },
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
            if !capabilities.tools.contains(&name) {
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
        let views = root.list("view", |value, pointer| {
            let mut view = Table::new(decode(value, &pointer)?, pointer.clone());
            let id: String = view.required("id")?;
            check_name(&format!("{pointer}/id"), &id)?;
            let title: String = view.required("title")?;
            validate_view_title(&title)
                .map_err(|code| Diagnostic::new(format!("{pointer}/title"), code))?;
            let spec: ViewSpec = view.required("spec")?;
            if !capabilities.slots.contains(&view_slot_name(&spec.slot)) {
                return Err(Diagnostic::new(
                    format!("{pointer}/spec/slot"),
                    "view slot is missing from capabilities.slots",
                ));
            }
            validate_view_spec(&spec)
                .map_err(|err| Diagnostic::new(format!("{pointer}/spec"), err))?;
            view.finish()?;
            Ok(PluginView { id, title, spec })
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
            ("tools", &capabilities.tools),
            ("points", &capabilities.points),
            ("slots", &capabilities.slots),
            ("tasks", &capabilities.tasks),
        ] {
            check_unique("capabilities", field, names.iter().map(String::as_str))?;
        }
        for (index, name) in capabilities.commands.iter().enumerate() {
            if !commands.iter().any(|spec| &spec.name == name) {
                return Err(Diagnostic::new(
                    format!("/capabilities/commands/{index}"),
                    "missing command declaration",
                ));
            }
        }
        for (index, slot) in capabilities.slots.iter().enumerate() {
            if !views.iter().any(|view| view_slot_name(&view.spec.slot) == *slot) {
                return Err(Diagnostic::new(
                    format!("/capabilities/slots/{index}"),
                    "missing view for this slot",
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

fn validate_service_ref(reference: &str) -> Result<(), Diagnostic> {
    let (name, version) = reference
        .split_once('@')
        .map_or((reference, None), |(name, version)| (name, Some(version)));
    let valid_component = |component: &str| {
        !matches!(component, "." | "..") && check_name("/capabilities/uses_services/0", component).is_ok()
    };
    if reference.len() > 128
        || !valid_component(name)
        || version.is_some_and(|v| !valid_component(v))
    {
        return Err(Diagnostic::new(
            "/capabilities/uses_services/0",
            "expected a service name with an optional version",
        ));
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
    if matches!(runner, PluginRunner::ServiceRef { .. })
        && capabilities
            .sandbox
            .is_some_and(|mode| mode != SandboxMode::ReadOnly)
    {
        return Err(Diagnostic::new(
            "/capabilities/sandbox",
            "services require a read-only sandbox",
        ));
    }
    let process = matches!(
        runner,
        PluginRunner::Command { .. } | PluginRunner::JsWorker { .. }
    );
    if !process {
        for (index, tool) in capabilities.tools.iter().enumerate() {
            if !cli_tools.iter().any(|spec| &spec.name == tool) {
                return Err(Diagnostic::new(
                    format!("/capabilities/tools/{index}"),
                    "tool requires a CLI declaration, run or entry",
                ));
            }
        }
        if capabilities.state {
            return Err(Diagnostic::new(
                "/capabilities/state",
                "plugin state requires run or entry",
            ));
        }
    }
    for (index, point) in capabilities.points.iter().enumerate() {
        let pointer = format!("/capabilities/points/{index}");
        if !is_guard_point(point) && HookPoint::parse(point).is_none() && point != "driver" {
            return Err(Diagnostic::new(pointer, "unknown extension point"));
        }
        if !process && !rules.iter().any(|rule| &rule.point == point) {
            return Err(Diagnostic::new(pointer, "point requires a rule, run or entry"));
        }
    }
    Ok(())
}

fn view_slot_name(slot: &ViewSlot) -> String {
    match slot {
        ViewSlot::SidebarLeft => "sidebar.left".to_owned(),
        ViewSlot::SidebarRight => "sidebar.right".to_owned(),
        ViewSlot::PanelBottom => "panel.bottom".to_owned(),
        ViewSlot::ComposerDock => "composer.dock".to_owned(),
        ViewSlot::StatusbarItems => "statusbar.items".to_owned(),
        ViewSlot::TopbarItems => "topbar.items".to_owned(),
        ViewSlot::StageMain => "stage.main".to_owned(),
        ViewSlot::RenderNode { kind } => format!("render.node:{kind}"),
        ViewSlot::RenderTool { name } => format!("render.tool:{name}"),
        ViewSlot::ToolCardActions { name } => format!("tool.card.actions:{name}"),
        ViewSlot::RenderBlob { ext } => format!("render.blob:{ext}"),
    }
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
