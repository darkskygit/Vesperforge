use std::path::{Path, PathBuf};

use rusqlite::{Connection, OptionalExtension, Transaction, params};
use serde_json::{Value, json};
use vf_harness_proto::events::{Envelope, ServerEvent};
use vf_harness_proto::layout::{BuiltinStageLayout, StageLayoutRef};
use vf_harness_proto::tree::{OpId, SessionAddr};
use vf_harness_proto::view::validate_stage_layout;

use super::{Ack, KernelError, SessionKernel, db, duplicate_ack, op_fingerprint, tree};

#[derive(Debug)]
pub struct SavedStageLayout {
    pub id: i64,
    pub workspace_root: String,
    pub title: String,
    pub layout: StageLayoutRef,
}

pub(super) fn normalized_workspace(path: &Path) -> Result<PathBuf, KernelError> {
    let absolute = std::path::absolute(path)?;
    if let Ok(root) = absolute.canonicalize() {
        return Ok(root);
    }
    crate::sandbox::resolve_existing_or_lexical(&absolute)
        .map(|(_, canonical)| canonical)
        .map_err(|err| KernelError::Invalid(format!("invalid workspace: {err}")))
}

pub(super) fn saved_layout(conn: &Connection, root: &str) -> Result<StageLayoutRef, KernelError> {
    let root = normalized_workspace(Path::new(root))?;
    let raw: Option<String> = conn
        .query_row(
            "SELECT layout_json FROM stage_layout WHERE workspace_root = ?1",
            [root.to_string_lossy()],
            |row| row.get(0),
        )
        .optional()?;
    raw.map_or_else(|| Ok(StageLayoutRef::default()), |raw| decode(&raw))
}

fn decode(raw: &str) -> Result<StageLayoutRef, KernelError> {
    serde_json::from_str(raw).map_err(|err| KernelError::Invalid(err.to_string()))
}

fn layout_event(addr: &SessionAddr, value: Value) -> ServerEvent {
    ServerEvent::DocPatch {
        session_uid: addr.session.clone(),
        scope: "stage_layout".to_owned(),
        plugin_id: "core".to_owned(),
        branch_id: Some(addr.branch.clone()),
        key: Some("saved".to_owned()),
        value,
    }
}

fn publish(
    tx: &Transaction<'_>,
    root: &Path,
    value: Value,
    first: Option<&SessionAddr>,
    envs: &mut Vec<Envelope>,
) -> Result<(), KernelError> {
    let mut stmt = tx.prepare(
        "SELECT s.id, s.uid, s.workspace_root, b.id FROM session s JOIN branch b ON b.session_id = s.id",
    )?;
    let rows = stmt.query_map([], |row| {
        Ok((
            row.get::<_, i64>(0)?,
            SessionAddr {
                session: row.get(1)?,
                branch: row.get(3)?,
            },
            row.get::<_, String>(2)?,
        ))
    })?;
    for row in rows {
        let (session, addr, stored_root) = row?;
        if first == Some(&addr)
            || !normalized_workspace(Path::new(&stored_root)).is_ok_and(|path| path == root)
        {
            continue;
        }
        envs.push(tree::log(
            tx,
            session,
            None,
            &addr,
            None,
            layout_event(&addr, value.clone()),
        )?);
    }
    Ok(())
}

impl SessionKernel {
    pub(super) fn set_stage_layout(
        &self,
        addr: &SessionAddr,
        op: &OpId,
        layout: StageLayoutRef,
    ) -> Result<Ack, KernelError> {
        let request = op_fingerprint(
            "set_stage_layout",
            json!({ "addr": addr, "layout": layout }),
        );
        let value = json!(layout);
        let (ack, envs) = self.write(|tx| {
            let session = tree::session(tx, &addr.session)?;
            if let Some(env) = tree::claim_op(tx, session.id, &op.0, &request)? {
                let ServerEvent::DocPatch { value, .. } = &env.ev else {
                    return Err(KernelError::Invalid("stage layout receipt is invalid".to_owned()));
                };
                return Ok((Ack { result: Some(value.clone()), ..duplicate_ack(&env) }, Vec::new()));
            }
            tree::branch(tx, session.id, addr)?;
            let root = normalized_workspace(Path::new(&session.workspace_root))?;
            let title = match &layout {
                StageLayoutRef::Builtin { template_id } => match template_id {
                    BuiltinStageLayout::Default => "Default",
                    BuiltinStageLayout::Focused => "Focused transcript",
                    BuiltinStageLayout::SplitCompare => "Split compare",
                    BuiltinStageLayout::Workbench => "Workbench",
                }.to_owned(),
                StageLayoutRef::Plugin { template_id, plugin_id, content_hash } => {
                    let unknown = || KernelError::Rejected {
                        code: "layout_unknown", message: "the layout is not loaded in this workspace",
                    };
                    let doc = self.inner.registry.plugin_doc(&root, plugin_id)
                        .filter(|doc| &doc.content_hash == content_hash)
                        .ok_or_else(unknown)?;
                    let view = doc.manifest.views.iter().find(|view| &view.id == template_id)
                        .ok_or_else(unknown)?;
                    if !doc.trusted
                        || super::actions::disabled_plugins(tx, session.id)?.contains(plugin_id)
                        || doc.health == crate::ext::breaker::Health::Quarantined
                        || validate_stage_layout(&view.spec).is_err()
                    {
                        return Err(KernelError::Rejected {
                            code: "layout_ineligible", message: "the template cannot be used as the stage layout",
                        });
                    }
                    view.title.clone()
                }
            };
            let root_text = root.to_string_lossy();
            if layout == StageLayoutRef::default() {
                tx.execute("DELETE FROM stage_layout WHERE workspace_root = ?1", [&root_text])?;
            } else {
                tx.execute(
                    "INSERT INTO stage_layout (workspace_root, layout_json, title, updated_ms)
                     VALUES (?1, ?2, ?3, ?4) ON CONFLICT (workspace_root) DO UPDATE
                     SET layout_json = excluded.layout_json, title = excluded.title, updated_ms = excluded.updated_ms",
                    params![root_text, value.to_string(), title, db::now_ms()],
                )?;
            }
            let first = tree::log(tx, session.id, Some(&op.0), addr, None, layout_event(addr, value.clone()))?;
            let ack = Ack { seq: first.seq, branch: Some(addr.branch.clone()), result: Some(value.clone()), ..Ack::default() };
            let mut envs = vec![first];
            publish(tx, &root, value, Some(addr), &mut envs)?;
            Ok((ack, envs))
        })?;
        self.emit(envs);
        Ok(ack)
    }

    pub fn saved_stage_layouts(&self) -> Result<Vec<SavedStageLayout>, KernelError> {
        self.with_db(|conn| {
            let mut stmt = conn.prepare_cached(
                "SELECT id, workspace_root, title, layout_json FROM stage_layout ORDER BY workspace_root",
            )?;
            let rows = stmt.query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get::<_, String>(3)?)))?;
            rows.map(|row| {
                let (id, workspace_root, title, raw) = row?;
                Ok(SavedStageLayout { id, workspace_root, title, layout: decode(&raw)? })
            }).collect()
        })
    }

    /// Resets one stored row by id, or all rows when no id is supplied.
    pub fn reset_stage_layouts(&self, id: Option<i64>) -> Result<(), KernelError> {
        let envs = self.write(|tx| {
            let roots = {
                let mut stmt = tx.prepare(
                    "SELECT workspace_root FROM stage_layout WHERE ?1 IS NULL OR id = ?1 ORDER BY id",
                )?;
                let rows = stmt.query_map([id], |row| row.get::<_, String>(0))?;
                rows.collect::<rusqlite::Result<Vec<_>>>()?
            };
            tx.execute("DELETE FROM stage_layout WHERE ?1 IS NULL OR id = ?1", [id])?;
            let mut envs = Vec::new();
            for root in roots {
                publish(tx, Path::new(&root), json!(StageLayoutRef::default()), None, &mut envs)?;
            }
            Ok(envs)
        })?;
        self.emit(envs);
        Ok(())
    }
}
