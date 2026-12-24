use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::sync::oneshot;
use vf_harness_proto::tree::{Node, SessionAddr};

use super::driver::RunStart;
use super::rollback::{RECEIPT_TEXT_LIMIT, ReceiptText, WriteReceipt};
use super::{Ack, KernelError, SessionKernel, active_run, canonical, lock};
use crate::ext::ToolOutput;
use crate::sandbox::{
    DenialEvidence, FileAccess, SandboxKind, SandboxMode, SandboxPolicy, ToolSandbox,
    resolve_existing_or_lexical,
};

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
struct GrantAdd {
    kind: FileAccess,
    path: PathBuf,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub(super) struct Grant {
    adds: [GrantAdd; 1],
    fingerprint: String,
}

pub(super) struct Offer {
    pub addr: SessionAddr,
    pub run: RunStart,
    pub revision: String,
    pub grant: Grant,
    pub answer: oneshot::Sender<bool>,
}

pub(super) struct FileException {
    pub target: PathBuf,
    pub policy: SandboxPolicy,
    pub exact_read: bool,
    adds: [GrantAdd; 1],
}

impl FileException {
    pub(super) fn grant(
        &self,
        principal: &str,
        call: i64,
        args: &Value,
        run: &RunStart,
        revision: &str,
    ) -> Grant {
        let material = json!([
            principal,
            call,
            canonical(args),
            self.adds,
            run.run_id,
            run.epoch,
            revision
        ]);
        Grant {
            adds: self.adds.clone(),
            fingerprint: format!("{:x}", Sha256::digest(material.to_string().as_bytes())),
        }
    }
}

fn path_forms(path: &Path) -> Option<[PathBuf; 2]> {
    let (lexical, real) = resolve_existing_or_lexical(path).ok()?;
    Some([lexical, real])
}

fn denied_paths(policy: &SandboxPolicy) -> Option<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for path in &policy.denied_read_paths {
        paths.extend(path_forms(Path::new(path))?);
    }
    Some(paths)
}

fn protected(paths: &[PathBuf], denied: &[PathBuf]) -> bool {
    paths
        .iter()
        .any(|path| denied.iter().any(|root| path.starts_with(root)))
}

fn overlaps(paths: &[PathBuf], denied: &[PathBuf]) -> bool {
    paths.iter().any(|path| {
        denied
            .iter()
            .any(|root| path.starts_with(root) || root.starts_with(path))
    })
}

fn forbidden_root(directory: &[PathBuf], workspace: &Path, policy: &SandboxPolicy) -> Option<bool> {
    const SYSTEM_ROOTS: [&str; 13] = [
        "/", "/System", "/usr", "/bin", "/sbin", "/etc", "/var", "/private", "/Library", "/opt",
        "/dev", "/proc", "/sys",
    ];
    let workspace = path_forms(workspace)?;
    let policy_root = match &policy.workspace_root {
        Some(root) => path_forms(Path::new(root))?.to_vec(),
        None => Vec::new(),
    };
    let home = match std::env::var_os("HOME") {
        Some(home) => path_forms(Path::new(&home))?.to_vec(),
        None => Vec::new(),
    };
    Some(directory.iter().any(|dir| {
        workspace
            .iter()
            .chain(&policy_root)
            .any(|root| root.starts_with(dir))
            || home.contains(dir)
            || SYSTEM_ROOTS.iter().any(|root| {
                dir == Path::new(root)
                    || path_forms(Path::new(root)).is_some_and(|forms| forms.contains(dir))
            })
    }))
}

pub(super) fn file_exception(
    outcome: &ToolSandbox,
    workspace: &Path,
    name: &str,
    args: &Value,
) -> Option<FileException> {
    let ToolSandbox::Denied {
        policy,
        evidence,
        access: Some(access),
    } = outcome
    else {
        return None;
    };
    if evidence.backend == SandboxKind::Unavailable
        || evidence.denied_op != "filesystem"
        || policy.mode == SandboxMode::DangerFullAccess
    {
        return None;
    }
    match (access, name) {
        (FileAccess::Read, "read") | (FileAccess::Write, "write" | "edit") => {}
        _ => return None,
    }
    // The frozen file argument is authoritative. Child diagnostics cannot grant access.
    let target_path = workspace
        .canonicalize()
        .ok()?
        .join(args.get("path")?.as_str()?);
    let target = path_forms(&target_path)?;
    let hinted = path_forms(Path::new(evidence.target_hint.as_deref()?))?;
    if target != hinted {
        return None;
    }
    let denied = denied_paths(policy)?;
    let is_protected = protected(&target, &denied);
    let mut policy = policy.clone();
    let addition = match access {
        FileAccess::Read => {
            if !target[1].is_file() {
                return None;
            }
            // The fixed file reader never needs write rights, even in a writable session.
            policy.mode = SandboxMode::ReadOnly;
            policy.workspace_root = None;
            policy.additional_writable_roots.clear();
            target[1].clone()
        }
        FileAccess::Write => {
            if policy.mode == SandboxMode::ReadOnly || overlaps(&target, &denied) {
                return None;
            }
            let lexical = path_forms(target[0].parent()?)?;
            let real = path_forms(target[1].parent()?)?;
            let parents = [
                lexical[0].clone(),
                lexical[1].clone(),
                real[0].clone(),
                real[1].clone(),
            ];
            if !real[1].is_dir()
                || overlaps(&parents, &denied)
                || forbidden_root(&parents, workspace, &policy)?
                || target[1].exists() && !target[1].is_file()
            {
                return None;
            }
            policy.workspace_root = None;
            policy.additional_writable_roots = vec![real[1].to_str()?.to_owned()];
            real[1].clone()
        }
    };
    Some(FileException {
        policy,
        target: target[1].clone(),
        exact_read: is_protected,
        adds: [GrantAdd {
            kind: *access,
            path: addition,
        }],
    })
}

fn line_diff_counts(before: &str, after: &str) -> (usize, usize) {
    let old_lines: Vec<&str> = before.lines().collect();
    let new_lines: Vec<&str> = after.lines().collect();
    let mut prefix = 0;
    while prefix < old_lines.len()
        && prefix < new_lines.len()
        && old_lines[prefix] == new_lines[prefix]
    {
        prefix += 1;
    }
    let mut suffix = 0;
    while suffix + prefix < old_lines.len()
        && suffix + prefix < new_lines.len()
        && old_lines[old_lines.len() - 1 - suffix] == new_lines[new_lines.len() - 1 - suffix]
    {
        suffix += 1;
    }
    (
        new_lines.len() - prefix - suffix,
        old_lines.len() - prefix - suffix,
    )
}

pub(super) fn result_details(
    out: &ToolOutput,
    grant: Option<&Grant>,
    name: &str,
    args: &Value,
    allowed: bool,
    is_core: bool,
    write_receipt: Option<&WriteReceipt>,
) -> Value {
    let mut details = details(out, grant);
    let builtin_write = is_core && !out.is_error && matches!(name, "write" | "edit");
    if !allowed && out.sandbox.is_none() && !builtin_write {
        return details;
    }
    if let Some(path) = args["path"].as_str() {
        details["path"] = json!(path);
    }
    if let Some(command) = args["command"].as_str() {
        details["command"] = json!(command);
    }
    if allowed {
        details["sandbox_allowed_once"] = json!(true);
    }
    if !is_core || out.is_error || (!allowed && !builtin_write) {
        return details;
    }

    let text = |key: &str| args[key].as_str().unwrap_or_default();
    let path = text("path");
    if let Some(extension) = Path::new(path).extension().and_then(|ext| ext.to_str()) {
        let language = match extension.to_ascii_lowercase().as_str() {
            "rs" => "rust",
            "js" | "mjs" | "cjs" | "jsx" => "javascript",
            "ts" | "tsx" => "typescript",
            "py" => "python",
            "json" => "json",
            "toml" => "toml",
            "yaml" | "yml" => "yaml",
            "md" => "markdown",
            "html" | "htm" => "html",
            "css" => "css",
            "sh" | "bash" | "zsh" => "shell",
            "sql" => "sql",
            "c" | "h" => "c",
            "cc" | "cpp" | "hpp" => "cpp",
            _ => "text",
        };
        details["language"] = json!(language);
    } else {
        details["language"] = json!("text");
    }
    match name {
        "read" => {
            let lines = out.content.lines().count();
            details["content"] = json!(out.content);
            details["start"] = json!(1);
            details["end"] = json!(lines);
            details["total_lines"] = json!(lines);
            details["truncated"] = json!(false);
        }
        "write" => {
            let content = text("content");
            details["bytes"] = json!(content.len());
            let after_text = if content.len() <= RECEIPT_TEXT_LIMIT {
                details["after"] = json!(content);
                Some(content)
            } else {
                details["after_unavailable"] = json!("too_large");
                None
            };
            match write_receipt {
                Some(receipt) => {
                    if let Some(created) = receipt.created {
                        details["created"] = json!(created);
                    }
                    if let Some(bytes) = receipt.before_bytes {
                        details["before_bytes"] = json!(bytes);
                    }
                    if let Some(lines) = receipt.before_lines {
                        details["before_lines"] = json!(lines);
                    }
                    match &receipt.before {
                        ReceiptText::Text(before) => {
                            details["before"] = json!(before);
                            if let Some(after) = after_text {
                                let (added, removed) = line_diff_counts(before, after);
                                details["added"] = json!(added);
                                details["removed"] = json!(removed);
                            }
                        }
                        ReceiptText::TooLarge => {
                            details["before_unavailable"] = json!("too_large");
                        }
                        ReceiptText::Binary => {
                            details["before_unavailable"] = json!("binary");
                        }
                        ReceiptText::Unavailable => {
                            details["before_unavailable"] = json!("unavailable");
                        }
                    }
                }
                None => {
                    details["before_unavailable"] = json!("unavailable");
                }
            }
        }
        "edit" => {
            let before = text("old");
            let after = text("new");
            if before.len() <= RECEIPT_TEXT_LIMIT {
                details["before"] = json!(before);
            } else {
                details["before_unavailable"] = json!("too_large");
            }
            if after.len() <= RECEIPT_TEXT_LIMIT {
                details["after"] = json!(after);
            } else {
                details["after_unavailable"] = json!("too_large");
            }
            let (added, removed) = line_diff_counts(before, after);
            details["added"] = json!(added);
            details["removed"] = json!(removed);
        }
        _ => {}
    }
    details
}

pub(super) fn details(out: &ToolOutput, grant: Option<&Grant>) -> Value {
    let Some(sandbox) = out.sandbox.as_deref() else {
        return json!({});
    };
    let sandbox = match sandbox {
        ToolSandbox::Failed { backend, error } => json!({
            "kind": "sandbox_failure", "error": error, "backend": backend,
            "message": out.content, "grant": null,
        }),
        ToolSandbox::Denied {
            policy,
            evidence,
            access,
        } => {
            let protected = evidence
                .target_hint
                .as_deref()
                .and_then(|path| path_forms(Path::new(path)))
                .zip(denied_paths(policy))
                .is_some_and(|(target, denied)| protected(&target, &denied));
            let DenialEvidence {
                backend,
                denied_op,
                target_hint,
                exit_code,
                stderr_excerpt,
                ..
            } = evidence;
            let mut item = json!({
                "backend": backend, "denied_op": denied_op, "target_hint": target_hint,
                "exit_code": exit_code, "stderr_excerpt": stderr_excerpt, "protected": protected,
            });
            if let Some(access) = access {
                item["access"] = json!(access);
            }
            json!({"kind": "policy_denied", "policy": policy, "denials": [item], "grant": grant})
        }
    };
    json!({"sandbox": sandbox})
}

impl SessionKernel {
    pub(super) fn clear_expired_grant(&self, node: &mut Node) {
        let Some(call) = node.call_node_id else {
            return;
        };
        let Some(grant) = node
            .meta
            .as_mut()
            .and_then(|meta| meta.get_mut("ui_details"))
            .and_then(|details| details.get_mut("sandbox"))
            .and_then(|sandbox| sandbox.get_mut("grant"))
        else {
            return;
        };
        if !grant.is_null() && !lock(&self.inner.sandbox_offers).contains_key(&call) {
            *grant = Value::Null;
        }
    }

    pub(super) fn current_run(
        &self,
        addr: &SessionAddr,
        run: &RunStart,
    ) -> Result<bool, KernelError> {
        self.with_db(|conn| {
            Ok(active_run(conn, run.session_id, &addr.branch)?
                .is_some_and(|active| active.id == run.run_id && active.epoch == run.epoch))
        })
    }

    /// The runs of each session that a sandbox offer of this process holds. `settle_sandbox` and
    /// `unpark` lock the offers before the database, so call this outside a database closure.
    pub(super) fn sandbox_waiting_runs(&self) -> HashMap<i64, Vec<i64>> {
        let mut runs = HashMap::<i64, Vec<i64>>::new();
        for offer in lock(&self.inner.sandbox_offers).values() {
            runs.entry(offer.run.session_id).or_default().push(offer.run.run_id);
        }
        runs
    }

    pub(super) fn settle_sandbox(
        &self,
        addr: &SessionAddr,
        allow: bool,
        input: &Value,
    ) -> Result<Ack, KernelError> {
        let call = input["call_node_id"]
            .as_i64()
            .ok_or_else(|| KernelError::Invalid("missing call_node_id".to_owned()))?;
        let mut offers = lock(&self.inner.sandbox_offers);
        let offer = offers
            .get(&call)
            .filter(|offer| offer.addr == *addr)
            .ok_or_else(|| KernelError::Stale("sandbox request is no longer pending".to_owned()))?;
        if allow {
            let grant: Grant = serde_json::from_value(input["grant"].clone())
                .map_err(|_| KernelError::Invalid("invalid sandbox grant".to_owned()))?;
            let revision = self.pin_workspace(addr)?.policy_revision();
            if grant != offer.grant {
                return Err(KernelError::Stale(
                    "sandbox grant does not match this call".to_owned(),
                ));
            }
            if revision != offer.revision || !self.current_run(addr, &offer.run)? {
                offers.remove(&call);
                return Err(KernelError::Stale(
                    "sandbox grant is no longer current".to_owned(),
                ));
            }
        }
        let offer = offers
            .remove(&call)
            .expect("sandbox offer was checked under the lock");
        offer
            .answer
            .send(allow)
            .map_err(|_| KernelError::Stale("sandbox request is no longer pending".to_owned()))?;
        Ok(Ack {
            node: Some(call),
            run: Some(offer.run.run_id),
            ..Ack::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::result_details;
    use crate::ext::ToolOutput;

    #[test]
    fn non_core_write_and_edit_do_not_get_builtin_file_details() {
        let out = ToolOutput::ok("ok");
        assert_eq!(
            result_details(
                &out,
                None,
                "write",
                &json!({"path": "a.txt", "content": "x"}),
                false,
                false,
                None,
            ),
            json!({})
        );
        assert_eq!(
            result_details(
                &out,
                None,
                "edit",
                &json!({"path": "a.txt", "old": "x", "new": "y"}),
                false,
                false,
                None,
            ),
            json!({})
        );
    }
}
