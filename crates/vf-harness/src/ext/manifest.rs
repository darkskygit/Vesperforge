//! Parse and validate declarative plugin manifests before any provider can run.

use std::collections::BTreeSet;
use std::fmt;
use std::path::{Component, Path};

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;
use vf_harness_proto::expr::{EvalBudget, Expr, parse_expr};
use vf_harness_proto::ext::{L0Rule, PluginCapabilities, PluginRunner, SandboxMode, ToolDecision};
use vf_harness_proto::view::{PluginView, validate_view_spec, validate_view_title};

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

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
pub enum CapabilityLevel {
    L0,
    L1,
    L2,
    L3,
    L4,
}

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
    pub version: String,
    pub description: String,
    pub levels: BTreeSet<CapabilityLevel>,
    pub capabilities: PluginCapabilities,
    pub runner: PluginRunner,
    pub rules: Vec<L0Rule>,
    pub commands: Vec<CommandSpec>,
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
        let (levels, capabilities): (BTreeSet<CapabilityLevel>, PluginCapabilities) =
            match root.fields.remove("capabilities") {
                None => ([CapabilityLevel::L0].into(), PluginCapabilities::default()),
                Some(toml::Value::Array(values)) => (
                    read_list(values, "/capabilities")?.into_iter().collect(),
                    PluginCapabilities::default(),
                ),
                Some(toml::Value::Table(fields)) => {
                    let mut table = Table::new(fields, "/capabilities".into());
                    let levels = table
                        .list("levels", |value, pointer| {
                            decode::<CapabilityLevel>(value, &pointer)
                        })?
                        .into_iter()
                        .collect();
                    let capabilities = PluginCapabilities {
                        points: table.list("points", decode_name)?,
                        tools: table.list("tools", decode_name)?,
                        slots: table.optional("slots")?.unwrap_or_default(),
                        uses_services: table.optional("uses_services")?.unwrap_or_default(),
                        sandbox: table.optional("sandbox")?,
                    };
                    table.finish()?;
                    (levels, capabilities)
                }
                Some(_) => {
                    return Err(Diagnostic::new(
                        "/capabilities",
                        "expected an array or table",
                    ));
                }
            };

        let argv: Option<Vec<String>> = root.optional("run")?;
        let entry: Option<String> = root.optional("entry")?;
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
            (None, None) => PluginRunner::Declarative,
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
            let spec = CommandSpec {
                name,
                description: command.optional("description")?.unwrap_or_default(),
                template: command.optional("template")?,
            };
            command.finish()?;
            Ok(spec)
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
            let spec = view.required("spec")?;
            validate_view_spec(&spec)
                .map_err(|err| Diagnostic::new(format!("{pointer}/spec"), err))?;
            view.finish()?;
            Ok(PluginView { id, title, spec })
        })?;
        let self_tests = root.list("self_test", |value, pointer| decode(value, &pointer))?;
        let description = root.optional("description")?.unwrap_or_default();
        root.finish()?;
        check_unique("rule", "id", rules.iter().map(|rule| rule.id.as_str()))?;
        check_unique(
            "command",
            "name",
            commands.iter().map(|spec| spec.name.as_str()),
        )?;
        check_unique(
            "section",
            "key",
            sections.iter().map(|spec| spec.key.as_str()),
        )?;
        check_unique("view", "id", views.iter().map(|spec| spec.id.as_str()))?;
        check_unique(
            "capabilities",
            "tools",
            capabilities.tools.iter().map(String::as_str),
        )?;
        check_unique(
            "capabilities",
            "points",
            capabilities.points.iter().map(String::as_str),
        )?;
        if (!rules.is_empty() || !commands.is_empty() || !sections.is_empty() || !views.is_empty())
            && !levels.contains(&CapabilityLevel::L0)
        {
            return Err(Diagnostic::new(
                "/capabilities",
                "declarative contributions require L0",
            ));
        }
        if (!capabilities.tools.is_empty() || !capabilities.points.is_empty())
            && !levels.contains(&CapabilityLevel::L1)
            && matches!(
                &runner,
                PluginRunner::Command { .. } | PluginRunner::JsWorker { .. }
            )
        {
            return Err(Diagnostic::new(
                "/capabilities",
                "process tools and guards require L1",
            ));
        }
        if matches!(&runner, PluginRunner::Declarative) && !capabilities.tools.is_empty() {
            return Err(Diagnostic::new(
                "/capabilities/tools",
                "declarative plugins cannot provide process tools",
            ));
        }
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
                levels,
                capabilities,
                runner,
                rules,
                commands,
                sections,
                views,
                self_tests,
            },
            predicates,
        })
    }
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

fn read_list<T: DeserializeOwned>(
    values: Vec<toml::Value>,
    path: &str,
) -> Result<Vec<T>, Diagnostic> {
    values
        .into_iter()
        .enumerate()
        .map(|(i, value)| decode(value, &format!("{path}/{i}")))
        .collect()
}

fn decode<T: DeserializeOwned>(value: toml::Value, path: &str) -> Result<T, Diagnostic> {
    value.try_into().map_err(|err| Diagnostic::new(path, err))
}

fn decode_name(value: toml::Value, pointer: String) -> Result<String, Diagnostic> {
    let s: String = decode(value, &pointer)?;
    check_name(&pointer, &s)?;
    Ok(s)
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
