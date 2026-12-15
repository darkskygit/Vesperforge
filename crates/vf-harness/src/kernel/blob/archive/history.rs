//! Convert local ledgers to inert metadata and GC roots on the corresponding nodes.
//! Never recreate a run, an execution record or a rollback target from an archive.

use std::collections::HashMap;
use std::path::{Component, Path};

use assetpack::{FileReadLimits, FileReader, Hash32, TransformDecoderRegistry};
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use vf_harness_proto::rollback::{
    FileRollbackChoice::{KeepCurrent, RestoreBefore},
    FileRollbackFileRow, FileRollbackFileState, FileRollbackImage, FileRollbackMeta,
    FileRollbackOutcome, FileRollbackRange,
};
use vf_harness_proto::tree::{BlobRef, Node, NodeKind};

use super::{invalid, json_error};
use crate::builtin::fs_write::Image;
use crate::kernel::model::MODEL_SELECTION_SOURCE;
use crate::kernel::{HOST_PROMPT_KEY, KernelError, blob, rollback};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Change {
    path: String,
    before: Image<FileRollbackImage>,
    after: Image<FileRollbackImage>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    class: String,
    state: String,
    final_args: Option<Value>,
    files: Vec<Change>,
}

#[derive(Serialize, Deserialize)]
struct Rollback {
    #[serde(flatten)]
    file: FileRollbackFileRow,
    restore: Image<FileRollbackImage>,
    replaced_mode: Option<u32>,
}

fn attach(
    conn: &Connection,
    node: &mut Node,
    slot: String,
    hash: String,
) -> Result<(), KernelError> {
    let facts = blob::facts(conn, &blob::parse_hash(&hash)?)?
        .ok_or_else(|| invalid("missing file image"))?;
    node.blobs.push(BlobRef {
        slot,
        content_hash: hash,
        recipe_hash: facts.recipe_hash.to_hex(),
        byte_len: facts.byte_len,
        mime: "application/octet-stream".into(),
        audience: None,
        image_size: None,
    });
    Ok(())
}

fn receipt(conn: &Connection, node: &mut Node) -> Result<(), KernelError> {
    let mut stmt = conn.prepare_cached(
        "SELECT class, state, before_recipe, after_recipe, receipt_recipe, final_args_json
         FROM exec WHERE call_node_id = ?1",
    )?;
    let mut rows = stmt.query([node.id])?;
    let Some(row) = rows.next()? else {
        return Ok(());
    };
    // Only a path copy of a running session sees an unsettled call. A call that may have
    // started keeps that uncertainty. One that never started leaves no receipt.
    let state = match row.get::<_, String>(1)?.as_str() {
        "intent" => "unknown".to_owned(),
        "awaiting" | "approved" => return Ok(()),
        settled => settled.to_owned(),
    };
    let mut receipt = Receipt {
        class: row.get(0)?,
        state,
        final_args: row
            .get::<_, Option<String>>(5)?
            .map(|v| serde_json::from_str(&v))
            .transpose()
            .map_err(json_error)?,
        files: vec![],
    };
    for (index, kind) in [(2, "before"), (3, "after"), (4, "receipt")] {
        if let Some(raw) = row.get::<_, Option<Vec<u8>>>(index)? {
            let recipe = Hash32::from_bytes(&raw).map_err(blob::blob_err)?;
            let store = blob::store(conn)?;
            let decoders = TransformDecoderRegistry::default();
            let bytes = FileReader::new(&store, &decoders, FileReadLimits::default())
                .read_file(recipe)
                .map_err(blob::blob_err)?;
            attach(
                conn,
                node,
                format!("exec:{kind}"),
                Hash32::sha3_256(&bytes).to_hex(),
            )?;
        }
    }
    let mut stmt = conn.prepare_cached(
        "SELECT file_path, before_blob_hash, after_blob_hash, before_json, after_json
         FROM fs_write_file WHERE call_node_id = ?1 ORDER BY file_path",
    )?;
    let mut rows = stmt.query([node.id])?;
    while let Some(r) = rows.next()? {
        let change = Change {
            path: r.get(0)?,
            before: serde_json::from_str(&r.get::<_, String>(3)?).map_err(json_error)?,
            after: serde_json::from_str(&r.get::<_, String>(4)?).map_err(json_error)?,
        };
        for (index, side, image) in [(1, "before", &change.before), (2, "after", &change.after)] {
            match (r.get::<_, Option<String>>(index)?, image) {
                (Some(hash), Image::Present(info)) if hash == info.hash => {
                    attach(conn, node, format!("write:{side}:{}", change.path), hash)?;
                }
                (None, Image::Unavailable | Image::Missing) => {}
                _ => return Err(invalid("inconsistent file image")),
            }
        }
        receipt.files.push(change);
    }
    metadata(node)?.insert(
        "archived_exec".into(),
        serde_json::to_value(receipt).map_err(json_error)?,
    );
    Ok(())
}

fn metadata(node: &mut Node) -> Result<&mut serde_json::Map<String, Value>, KernelError> {
    node.meta
        .get_or_insert_with(|| json!({}))
        .as_object_mut()
        .ok_or_else(|| invalid("invalid node metadata"))
}

pub(super) fn collect(conn: &Connection, node: &mut Node) -> Result<(), KernelError> {
    match node.kind {
        NodeKind::ToolCall => receipt(conn, node)?,
        NodeKind::FileRollback => {
            let rows = rollback::stored_file_rows(conn, node.id)?;
            let mut archived = Vec::new();
            for mut row in rows {
                // A rollback still running in the source has no known outcome in a copy.
                if row.state == FileRollbackFileState::Intent {
                    row.state = FileRollbackFileState::Unknown;
                    row.outcome = None;
                }
                let (raw, replaced_mode): (String, Option<u32>) = conn.query_row(
                    "SELECT restore_json, replaced_mode FROM file_rollback_file WHERE node_id = ?1 AND file_path = ?2",
                    rusqlite::params![node.id, row.path], |r| Ok((r.get(0)?, r.get(1)?)))?;
                let restore: Image<FileRollbackImage> =
                    serde_json::from_str(&raw).map_err(json_error)?;
                if let Image::Present(info) = &restore {
                    attach(
                        conn,
                        node,
                        format!("restore:{}", row.path),
                        info.hash.clone(),
                    )?;
                }
                if let Some(hash) = &row.saved_blob_hash {
                    attach(conn, node, format!("saved:{}", row.path), hash.clone())?;
                }
                for (i, image) in row.preserved.iter().enumerate() {
                    attach(
                        conn,
                        node,
                        format!("preserved:{i}:{}", row.path),
                        image.hash.clone(),
                    )?;
                }
                archived.push(Rollback {
                    file: row,
                    restore,
                    replaced_mode,
                });
            }
            if !archived.is_empty() {
                metadata(node)?.insert(
                    "archived_rollback".into(),
                    serde_json::to_value(archived).map_err(json_error)?,
                );
            }
        }
        _ => {}
    }
    if let Some(meta) = &mut node.meta {
        if node.kind == NodeKind::Config && meta["source"] == "host" {
            meta["source"] = json!("archived_host");
        }
        if node.kind == NodeKind::Config && meta["source"] == MODEL_SELECTION_SOURCE {
            let object = meta.as_object_mut().expect("the source is an object field");
            object.remove("model");
            object.remove("effort");
            object.insert("source".to_owned(), json!("archived_model_selection"));
        }
        if let Some(grant) = meta.pointer_mut("/ui_details/sandbox/grant") {
            *grant = Value::Null;
        }
        if node.kind == NodeKind::ToolCall
            && let Some(object) = meta.as_object_mut()
        {
            object.remove("thought");
        }
    }
    // A live host looks up its section by slot. A system message would also enter
    // a future request directly, so keep its text on an inert configuration node.
    for b in &mut node.blobs {
        if b.slot == HOST_PROMPT_KEY {
            b.slot = format!("history:{HOST_PROMPT_KEY}");
        }
    }
    if node.kind == NodeKind::System {
        node.kind = NodeKind::Config;
        metadata(node)?.insert("source".into(), json!("archived_system"));
    }
    Ok(())
}

fn relative(path: &str) -> Result<(), KernelError> {
    if path.is_empty()
        || path.contains('\0')
        || !Path::new(path)
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
    {
        return Err(invalid("invalid relative file name"));
    }
    Ok(())
}

pub(super) fn check(
    node: &Node,
    slots: &HashMap<&str, &BlobRef>,
) -> Result<Option<FileRollbackRange>, KernelError> {
    let meta = node.meta.as_ref().unwrap_or(&Value::Null);
    if node.kind == NodeKind::Config
        && (meta["source"] == "host" || meta["source"] == MODEL_SELECTION_SOURCE)
        || node.kind == NodeKind::System
        || node.blobs.iter().any(|b| b.slot == HOST_PROMPT_KEY)
        || !meta["ui_details"]["sandbox"]["grant"].is_null()
        || node.kind == NodeKind::ToolCall && !meta["thought"].is_null()
    {
        return Err(invalid("active host or provider data"));
    }
    let check = |slot: String, hash: &str, len: Option<u64>| {
        if slots
            .get(slot.as_str())
            .is_some_and(|b| b.content_hash == hash && len.is_none_or(|n| n == b.byte_len))
        {
            Ok(())
        } else {
            Err(invalid("missing image binding"))
        }
    };
    if let Some(value) = meta.get("archived_exec") {
        let receipt: Receipt = serde_json::from_value(value.clone()).map_err(json_error)?;
        if node.kind != NodeKind::ToolCall
            || !matches!(
                receipt.class.as_str(),
                "fs_write" | "plugin" | "mcp" | "shell" | "read"
            )
            || !matches!(
                receipt.state.as_str(),
                "done" | "failed" | "denied" | "unknown"
            )
        {
            return Err(invalid("invalid historical receipt"));
        }
        for file in receipt.files {
            relative(&file.path)?;
            for (side, image) in [("before", file.before), ("after", file.after)] {
                if let Image::Present(info) = image {
                    check(
                        format!("write:{side}:{}", file.path),
                        &info.hash,
                        Some(info.bytes),
                    )?;
                }
            }
        }
    }
    if node.kind == NodeKind::FileRollback {
        if !meta["range"].is_object() {
            return Err(invalid("missing rollback range"));
        }
        let record: FileRollbackMeta = serde_json::from_value(meta.clone()).map_err(json_error)?;
        let mut files = HashMap::new();
        for file in record.files {
            relative(&file.path)?;
            if files
                .insert(file.path, (file.choice, file.saved_blob_hash))
                .is_some()
            {
                return Err(invalid("duplicate rollback file"));
            }
        }
        let rows: Vec<Rollback> = meta
            .get("archived_rollback")
            .cloned()
            .map(serde_json::from_value)
            .transpose()
            .map_err(json_error)?
            .unwrap_or_default();
        for Rollback {
            file: row, restore, ..
        } in rows
        {
            let (choice, saved) = files
                .remove(&row.path)
                .ok_or_else(|| invalid("unknown or duplicate rollback outcome"))?;
            if saved != row.saved_blob_hash || row.node_id != node.id {
                return Err(invalid("inconsistent rollback file"));
            }
            use FileRollbackOutcome::*;
            let valid = match (choice, row.state, row.outcome) {
                (KeepCurrent, FileRollbackFileState::Done, Some(Kept)) => saved.is_none(),
                (RestoreBefore, FileRollbackFileState::Unknown, None) => true,
                (RestoreBefore, FileRollbackFileState::Done, Some(outcome)) => match outcome {
                    Pending | Kept => false,
                    Restored => saved.is_some() && matches!(restore, Image::Present(_)),
                    Recreated => saved.is_none() && matches!(restore, Image::Present(_)),
                    Deleted => matches!(restore, Image::Missing),
                    Stale | Failed => true,
                },
                _ => false,
            };
            if !valid {
                return Err(invalid("inconsistent rollback outcome"));
            }
            if let Some(hash) = saved {
                check(format!("saved:{}", row.path), &hash, None)?;
            }
            if let Image::Present(info) = restore {
                check(
                    format!("restore:{}", row.path),
                    &info.hash,
                    Some(info.bytes),
                )?;
            }
            for (i, image) in row.preserved.iter().enumerate() {
                check(
                    format!("preserved:{i}:{}", row.path),
                    &image.hash,
                    Some(image.bytes),
                )?;
            }
        }
        if !files.is_empty() {
            return Err(invalid("missing rollback outcome"));
        }
        return Ok(Some(record.range));
    }
    Ok(None)
}
