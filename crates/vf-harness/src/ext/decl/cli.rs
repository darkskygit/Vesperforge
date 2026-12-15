use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use vf_harness_proto::tree::ExecClass;

use crate::builtin::tools::collect_command;
use crate::ext::manifest::Diagnostic;
use crate::ext::reload::{PluginGate, SpawnFailure};
use crate::ext::{BoxFuture, Tool, ToolCtx, ToolOutput, ToolSpec};
use crate::sandbox::{
    FailureKind, SandboxBackend, SandboxPolicy, ToolSandbox, prepare_command, with_default_denials,
};

const MAX_ARGS: usize = 64;
const MAX_ARG_BYTES: usize = 8 * 1024;
const MAX_ARGV_BYTES: usize = 64 * 1024;
const ARGV_TOO_LARGE: &str = "CLI arguments exceed their total size limit";

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum CliTemplateArg {
    Literal(String),
    Parameter { param: String },
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CliTemplateSpec {
    pub name: String,
    pub description: String,
    pub argv: Vec<CliTemplateArg>,
}

impl CliTemplateSpec {
    pub(crate) fn validate(&self, pointer: &str) -> Result<(), Diagnostic> {
        if self.argv.is_empty() || self.argv.len() > MAX_ARGS {
            return Err(Diagnostic::new(
                format!("{pointer}/argv"),
                "expected between 1 and 64 arguments",
            ));
        }
        let mut bytes = match self.argv.first() {
            Some(CliTemplateArg::Literal(program)) if is_system_path(program) => program.len() + 1,
            _ => {
                return Err(Diagnostic::new(
                    format!("{pointer}/argv/0"),
                    "expected a fixed path in /bin or /usr/bin",
                ));
            }
        };
        for (index, arg) in self.argv.iter().enumerate().skip(1) {
            let fixed_bytes = match arg {
                CliTemplateArg::Literal(value) if valid_arg(value) => value.len(),
                CliTemplateArg::Literal(_) => {
                    return Err(Diagnostic::new(
                        format!("{pointer}/argv/{index}"),
                        "argument exceeds its size limit or contains NUL",
                    ));
                }
                CliTemplateArg::Parameter { param } if valid_parameter_name(param) => 0,
                CliTemplateArg::Parameter { .. } => {
                    return Err(Diagnostic::new(
                        format!("{pointer}/argv/{index}/param"),
                        "expected a name of up to 64 letters, digits or underscores beginning with a letter or underscore",
                    ));
                }
            };
            bytes += fixed_bytes + 1;
            if bytes > MAX_ARGV_BYTES {
                return Err(Diagnostic::new(
                    format!("{pointer}/argv/{index}"),
                    ARGV_TOO_LARGE,
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn program(&self) -> &str {
        match self.argv.first() {
            Some(CliTemplateArg::Literal(program)) => program,
            _ => unreachable!("validated CLI template has a fixed program"),
        }
    }

    fn names(&self) -> BTreeSet<&str> {
        self.argv
            .iter()
            .filter_map(|arg| match arg {
                CliTemplateArg::Parameter { param } => Some(param.as_str()),
                CliTemplateArg::Literal(_) => None,
            })
            .collect()
    }

    fn parameters(&self) -> Value {
        let required = self.names();
        let properties: serde_json::Map<_, _> = required
            .iter()
            .map(|name| ((*name).to_owned(), json!({"type": "string"})))
            .collect();
        json!({
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": false,
        })
    }

    fn expand<'a>(&'a self, input: &'a Value) -> Result<Vec<&'a str>, String> {
        let values = input
            .as_object()
            .ok_or_else(|| "expected a CLI template argument object".to_owned())?;
        let names = self.names();
        if let Some(name) = values.keys().find(|key| !names.contains(key.as_str())) {
            return Err(format!("unknown CLI parameter {name}"));
        }
        let mut argv = Vec::with_capacity(self.argv.len());
        let mut bytes = 0;
        for arg in &self.argv {
            let value = match arg {
                CliTemplateArg::Literal(value) => value.as_str(),
                CliTemplateArg::Parameter { param } => values
                    .get(param)
                    .and_then(Value::as_str)
                    .filter(|value| valid_arg(value))
                    .ok_or_else(|| {
                        format!("expected a bounded string for CLI parameter {param}")
                    })?,
            };
            bytes += value.len() + 1;
            if bytes > MAX_ARGV_BYTES {
                return Err(ARGV_TOO_LARGE.to_owned());
            }
            argv.push(value);
        }
        Ok(argv)
    }
}

fn valid_arg(value: &str) -> bool {
    value.len() <= MAX_ARG_BYTES && !value.contains('\0')
}

fn valid_parameter_name(name: &str) -> bool {
    let mut bytes = name.bytes();
    name.len() <= 64
        && bytes
            .next()
            .is_some_and(|byte| byte == b'_' || byte.is_ascii_alphabetic())
        && bytes.all(|byte| byte == b'_' || byte.is_ascii_alphanumeric())
}

fn is_system_path(path: &str) -> bool {
    path.rsplit_once('/').is_some_and(|(dir, name)| {
        matches!(dir, "/bin" | "/usr/bin")
            && !name.is_empty()
            && name.len() <= 128
            && name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || b"_-".contains(&byte))
    })
}

#[cfg(unix)]
fn default_system_tool(name: &str) -> bool {
    matches!(
        name,
        "cat"
            | "cmp"
            | "cut"
            | "du"
            | "grep"
            | "head"
            | "ls"
            | "od"
            | "printf"
            | "stat"
            | "tail"
            | "tr"
            | "uniq"
            | "wc"
    )
}

#[cfg(unix)]
fn is_system_target(canonical: &std::path::Path, requested_name: &str) -> bool {
    let Some(raw) = canonical.to_str() else {
        return false;
    };
    let in_system_dir = is_system_path(raw)
        || raw.starts_with("/usr/lib/")
        || raw.starts_with("/usr/libexec/");
    if !in_system_dir {
        return false;
    }
    let Some(file_name) = canonical.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    file_name == requested_name
        || matches!(file_name, "coreutils" | "gnu-coreutils" | "uutils-coreutils")
        || file_name.strip_prefix("uu-") == Some(requested_name)
        || file_name.strip_prefix("gnu-") == Some(requested_name)
}

#[cfg(unix)]
fn system_program(program: &str) -> Result<PathBuf, String> {
    use std::os::unix::fs::MetadataExt;
    use std::path::Path;

    let path = Path::new(program);
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    if !is_system_path(program) || !default_system_tool(name) {
        return Err("CLI program is outside the supported system tools".to_owned());
    }
    for component in path.ancestors() {
        let meta = std::fs::symlink_metadata(component)
            .map_err(|err| format!("inspect CLI program: {err}"))?;
        if meta.uid() != 0 || (!meta.file_type().is_symlink() && meta.mode() & 0o022 != 0) {
            return Err("CLI program is in a path writable by non-root users".to_owned());
        }
    }
    let canonical = path
        .canonicalize()
        .map_err(|err| format!("resolve CLI program: {err}"))?;
    if !is_system_target(&canonical, name) {
        return Err("CLI program is outside the supported system tools".to_owned());
    }
    for component in canonical.ancestors() {
        let meta = component
            .metadata()
            .map_err(|err| format!("inspect CLI program: {err}"))?;
        if meta.uid() != 0 || meta.mode() & 0o022 != 0 {
            return Err("CLI program is in a path writable by non-root users".to_owned());
        }
        if component == canonical.as_path()
            && (!meta.is_file() || meta.mode() & 0o111 == 0 || meta.mode() & 0o6000 != 0)
        {
            return Err("CLI program must be an executable file without set-id bits".to_owned());
        }
    }
    if canonical.file_name() == path.file_name() {
        Ok(canonical)
    } else {
        Ok(path.to_path_buf())
    }
}

#[cfg(not(unix))]
fn system_program(_program: &str) -> Result<PathBuf, String> {
    Err("protected system CLI programs are unavailable on this host".to_owned())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FrozenCli {
    input: serde_json::Map<String, Value>,
    argv: Vec<String>,
    hash: String,
}

pub(crate) struct CliTemplateTool {
    template: CliTemplateSpec,
    program: PathBuf,
    spec: ToolSpec,
    gate: Arc<PluginGate>,
    policy: SandboxPolicy,
    timeout: Duration,
    backend: Arc<dyn SandboxBackend>,
}

impl CliTemplateTool {
    pub(crate) fn new(
        template: CliTemplateSpec,
        gate: Arc<PluginGate>,
        policy: SandboxPolicy,
        timeout: Duration,
        backend: Arc<dyn SandboxBackend>,
        class: Option<vf_harness_proto::ext::PluginToolClass>,
    ) -> Result<Self, String> {
        template.validate("").map_err(|err| err.to_string())?;
        let program = system_program(template.program())?;
        let spec = ToolSpec {
            name: template.name.clone(),
            description: template.description.clone(),
            class: match class {
                Some(vf_harness_proto::ext::PluginToolClass::Read) => ExecClass::Read,
                Some(vf_harness_proto::ext::PluginToolClass::Actuate) => ExecClass::Plugin,
                _ => ExecClass::Shell,
            },
            parameters: crate::ext::canonicalize_json_keys(template.parameters()),
        };
        Ok(Self {
            template,
            program,
            spec,
            gate,
            policy: policy.tighten(&SandboxPolicy::read_only()),
            timeout,
            backend,
        })
    }

    fn frozen(&self, args: Value) -> Result<FrozenCli, String> {
        let frozen: FrozenCli =
            serde_json::from_value(args).map_err(|_| "expected frozen CLI arguments".to_owned())?;
        if frozen.hash != self.gate.hash
            || frozen.input.len() != self.template.names().len()
            || frozen.argv.len() != self.template.argv.len()
            || !self
                .template
                .argv
                .iter()
                .zip(&frozen.argv)
                .all(|(arg, value)| match arg {
                    CliTemplateArg::Literal(literal) => literal == value,
                    CliTemplateArg::Parameter { param } => {
                        frozen.input.get(param).and_then(Value::as_str) == Some(value.as_str())
                    }
                })
        {
            return Err("frozen CLI arguments do not match the granted template".to_owned());
        }
        Ok(frozen)
    }

    fn sandbox_failure(&self, error: FailureKind, message: String) -> ToolOutput {
        ToolOutput {
            sandbox: Some(Box::new(ToolSandbox::Failed {
                backend: self.backend.kind(),
                error,
            })),
            ..ToolOutput::error(message)
        }
    }
}

impl Tool for CliTemplateTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn freeze_args(&self, input: Value) -> Result<Value, String> {
        let argv = self.template.expand(&input)?;
        Ok(json!({"input": input, "argv": argv, "hash": self.gate.hash}))
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async move {
            if !ctx
                .workspace
                .canonicalize()
                .is_ok_and(|path| path == self.gate.workspace)
            {
                return ToolOutput::error("CLI tool belongs to another workspace");
            }
            let frozen = match self.frozen(args) {
                Ok(frozen) => frozen,
                Err(err) => return ToolOutput::error(err),
            };
            if let Err(err) = self.gate.check_source() {
                return ToolOutput::error(err.to_string());
            }
            let policy = match with_default_denials(&self.policy) {
                Ok(policy) => policy,
                Err(err) => return self.sandbox_failure(err.failure_kind(), err.to_string()),
            };
            let mut command = match prepare_command(
                self.backend.as_ref(),
                &self.program,
                &frozen.argv[1..],
                &self.gate.workspace,
                &[],
                &policy,
            )
            .and_then(|prepared| prepared.into_command())
            {
                Ok(command) => command,
                Err(err) => return self.sandbox_failure(err.failure_kind(), err.to_string()),
            };
            command.env_clear().env("PATH", "/usr/bin:/bin");
            let child = match self.gate.spawn(&mut command, self.backend.kind()).await {
                Ok(child) => child,
                Err(err @ (SpawnFailure::ProviderStart(_) | SpawnFailure::Execution(_))) => {
                    return self.sandbox_failure(FailureKind::RunnerCrashed, err.to_string());
                }
                Err(err @ (SpawnFailure::Inactive | SpawnFailure::Unavailable(_))) => {
                    return ToolOutput::error(err.to_string());
                }
            };
            drop(command);
            collect_command(
                child,
                Some(u64::try_from(self.timeout.as_millis()).unwrap_or(u64::MAX)),
                self.backend.kind(),
                policy,
            )
            .await
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn template() -> CliTemplateSpec {
        serde_json::from_value(json!({
            "name": "fixture_print",
            "description": "Print two copies of an argument",
            "argv": ["/usr/bin/printf", "%s:%s", {"param": "text"}, {"param": "text"}],
        }))
        .unwrap()
    }

    #[test]
    fn one_parameter_can_fill_multiple_arguments_without_tokenization() {
        let template = template();
        let value = "quoted 'text' with spaces; $(printf unchanged)";
        let input = json!({"text": value});
        assert_eq!(template.parameters()["required"], json!(["text"]));
        assert_eq!(
            template.expand(&input).unwrap(),
            ["/usr/bin/printf", "%s:%s", value, value]
        );
    }

    #[test]
    fn arguments_require_bounded_strings_and_reject_extra_keys() {
        let template = template();
        for value in [
            json!(null),
            json!({}),
            json!({"text": 1}),
            json!({"text": "a\0b"}),
            json!({"text": "a".repeat(MAX_ARG_BYTES + 1)}),
            json!({"text": "hello", "argv": ["/bin/sh"]}),
        ] {
            assert!(template.expand(&value).is_err(), "{value}");
        }
    }

    #[test]
    fn validation_counts_terminators_before_any_parameter_is_expanded() {
        let mut template = template();
        template.argv.truncate(1);
        let full_args = 7;
        let tail =
            MAX_ARGV_BYTES - (template.program().len() + 1) - full_args * (MAX_ARG_BYTES + 1);
        template.argv.extend(std::iter::repeat_n(
            CliTemplateArg::Literal("a".repeat(MAX_ARG_BYTES)),
            full_args,
        ));
        for extra in [0, 1] {
            template.argv.truncate(full_args + 1);
            template
                .argv
                .push(CliTemplateArg::Literal("a".repeat(tail - 2 + extra)));
            template.argv.push(CliTemplateArg::Parameter {
                param: "text".into(),
            });
            let result = template.validate("/cli_tool/3");
            if extra == 0 {
                result.unwrap();
            } else {
                let error = result.unwrap_err();
                assert_eq!(error.pointer, "/cli_tool/3/argv/9");
                assert_eq!(error.message, ARGV_TOO_LARGE);
            }
        }
    }

    #[test]
    fn expansion_counts_each_use_of_a_repeated_parameter() {
        let mut template = template();
        template.argv.truncate(1);
        let repetitions = 7;
        let tail =
            MAX_ARGV_BYTES - (template.program().len() + 1) - repetitions * (MAX_ARG_BYTES + 1);
        template.argv.extend(std::iter::repeat_n(
            CliTemplateArg::Parameter {
                param: "text".into(),
            },
            repetitions,
        ));
        template.argv.push(CliTemplateArg::Parameter {
            param: "tail".into(),
        });
        template.validate("/cli_tool/0").unwrap();

        let input = json!({"text": "a".repeat(MAX_ARG_BYTES), "tail": "b".repeat(tail - 1)});
        let argv = template.expand(&input).unwrap();
        assert_eq!(
            argv.iter().map(|arg| arg.len() + 1).sum::<usize>(),
            MAX_ARGV_BYTES
        );
        let input = json!({"text": "a".repeat(MAX_ARG_BYTES), "tail": "b".repeat(tail)});
        assert_eq!(template.expand(&input).unwrap_err(), ARGV_TOO_LARGE);
    }

    #[cfg(unix)]
    #[test]
    fn system_selection_rejects_shell_and_command_dispatchers() {
        for name in ["sh", "bash", "env", "xargs", "find", "awk", "python3"] {
            assert!(!default_system_tool(name), "{name}");
        }
        assert!(is_system_target(std::path::Path::new("/usr/bin/printf"), "printf"));
        assert!(is_system_target(
            std::path::Path::new("/usr/lib/cargo/bin/coreutils/printf"),
            "printf"
        ));
        assert!(is_system_target(std::path::Path::new("/usr/bin/coreutils"), "printf"));
        assert!(is_system_target(
            std::path::Path::new("/usr/lib/cargo/bin/coreutils/uu-uniq"),
            "uniq"
        ));
        for bad in [
            "/usr/bin/sh",
            "/usr/bin/busybox",
            "/usr/local/bin/printf",
            "/tmp/printf",
        ] {
            assert!(!is_system_target(std::path::Path::new(bad), "printf"), "{bad}");
        }
    }
}
