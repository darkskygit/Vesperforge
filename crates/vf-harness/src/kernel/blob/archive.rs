//! A snapshot of committed history, independent of the local database schema.
//!
//! Version 1 is an eight byte tag, a little endian u64 JSON length, the manifest,
//! raw file contents in ascending SHA3-256 order and a SHA3-256 of all preceding
//! bytes. Bindings give the exact file lengths. There are no paths to extract,
//! compressed lengths to trust or references to resolve in the destination.

mod history;
mod validate;

use std::collections::HashMap;
use std::path::PathBuf;

use assetpack::Hash32;
use rusqlite::{Connection, Transaction, params};
use serde::{Deserialize, Serialize};
use vf_harness_proto::tree::{Branch, Node, SessionAddr};

use super::{Prepared, prepare, save, store};
use crate::kernel::{KernelError, LIVE, SessionKernel, layout, tree};

const MAGIC: &[u8; 8] = b"VFSESS\0\x01";
const MAX_ARCHIVE: usize = 512 * 1024 * 1024;
const MAX_MANIFEST: usize = 16 * 1024 * 1024;
const MAX_ROWS: usize = 100_000;

fn invalid(why: &str) -> KernelError {
    KernelError::Invalid(format!("invalid session archive: {why}"))
}

fn json_error(error: serde_json::Error) -> KernelError {
    invalid(&error.to_string())
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    session: String,
    title: String,
    active_branch: String,
    created_ms: i64,
    branches: Vec<Branch>,
    nodes: Vec<Node>,
    generations: Vec<Generation>,
    state: Vec<State>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Generation {
    id: i64,
    registry_rev: i64,
    provider: String,
    protocol: String,
    model: String,
    weights_digest: Option<String>,
    tokens_in: Option<i64>,
    tokens_out: Option<i64>,
    cache_read: Option<i64>,
    cache_write: Option<i64>,
}

// A null node selects session scope. Keep SQL NULL distinct from the JSON text "null".
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct State {
    node: Option<i64>,
    plugin: String,
    key: String,
    value_json: Option<String>,
}

impl SessionKernel {
    /// Exports all committed branches of an idle session, including detached nodes.
    /// The archive contains private history, plugin data, prompt text and file images.
    /// Its checksum detects corruption. It does not authenticate the author.
    pub fn export_session(&self, session: &str) -> Result<Vec<u8>, KernelError> {
        let mut bytes = self.with_db(|conn| {
            let tx = conn.transaction()?;
            let mut manifest = Manifest::read(&tx, session)?;
            let files = manifest.validate()?;
            let mut bytes = MAGIC.to_vec();
            bytes.extend_from_slice(&[0; 8]);
            serde_json::to_writer(&mut bytes, &manifest).map_err(json_error)?;
            let len = bytes.len() - 16;
            if len > MAX_MANIFEST {
                return Err(invalid("manifest too large"));
            }
            bytes[8..16].copy_from_slice(&(len as u64).to_le_bytes());
            for (hash, file) in files {
                if file.len > MAX_ARCHIVE - 32 - bytes.len() {
                    return Err(invalid("archive too large"));
                }
                let (data, _) = super::get(&tx, &hash)?.ok_or_else(|| invalid("missing file"))?;
                let facts = super::facts(&tx, &super::parse_hash(&hash)?)?
                    .ok_or_else(|| invalid("missing recipe"))?;
                if data.len() != file.len
                    || Hash32::sha3_256(&data).to_hex() != hash
                    || facts.recipe_hash.to_hex() != file.recipe
                {
                    return Err(invalid("inconsistent stored file"));
                }
                bytes.extend_from_slice(&data);
            }
            Ok(bytes)
        })?;
        let digest = Hash32::sha3_256(&bytes);
        bytes.extend_from_slice(digest.as_bytes());
        Ok(bytes)
    }

    /// Creates a fresh session in a caller-selected workspace. This never attaches
    /// a host, loads a plugin, resumes a run or grants access to a file.
    pub fn import_session(&self, cwd: PathBuf, archive: &[u8]) -> Result<SessionAddr, KernelError> {
        if !(48..=MAX_ARCHIVE).contains(&archive.len()) || !archive.starts_with(MAGIC) {
            return Err(invalid("bad header or size"));
        }
        let (bytes, checksum) = archive.split_at(archive.len() - 32);
        if Hash32::sha3_256(bytes).as_bytes().as_slice() != checksum {
            return Err(invalid("checksum mismatch"));
        }
        let len = u64::from_le_bytes(
            bytes[8..16]
                .try_into()
                .map_err(|_| invalid("short header"))?,
        );
        if len > MAX_MANIFEST as u64 {
            return Err(invalid("manifest too large"));
        }
        let (json, mut payload) = bytes[16..]
            .split_at_checked(len as usize)
            .ok_or_else(|| invalid("short manifest"))?;
        let mut manifest: Manifest = serde_json::from_slice(json).map_err(json_error)?;
        let mut prepared = Vec::new();
        for (hash, file) in manifest.validate()? {
            let (data, remaining) = payload
                .split_at_checked(file.len)
                .ok_or_else(|| invalid("short file"))?;
            let item = prepare(data)?;
            if item.content_hash.to_hex() != hash || item.recipe_hash.to_hex() != file.recipe {
                return Err(invalid("file hash or recipe mismatch"));
            }
            prepared.push(item);
            payload = remaining;
        }
        if !payload.is_empty() {
            return Err(invalid("unexpected file data"));
        }
        let cwd = layout::normalized_workspace(&cwd)?;
        let root = cwd
            .to_str()
            .ok_or_else(|| invalid("workspace is not UTF-8"))?;
        self.write(|tx| manifest.insert(tx, root, &prepared))
    }
}

impl Manifest {
    fn read(conn: &Connection, uid: &str) -> Result<Self, KernelError> {
        let id = tree::session(conn, uid)?.id;
        let busy: bool = conn.query_row(&format!(
            "SELECT EXISTS (SELECT 1 FROM run WHERE session_id = ?1 AND {LIVE})
             OR EXISTS (SELECT 1 FROM host_action_pending WHERE session_id = ?1 AND state = 'pending')
             OR EXISTS (SELECT 1 FROM file_rollback_file f JOIN node n ON n.id = f.node_id
                        WHERE n.session_id = ?1 AND f.state = 'intent')
             OR EXISTS (SELECT 1 FROM exec e JOIN node n ON n.id = e.call_node_id
                        WHERE n.session_id = ?1 AND e.state IN ('intent','approved','awaiting'))"
        ), [id], |r| r.get(0))?;
        if busy {
            return Err(KernelError::Busy("session has pending work".into()));
        }
        let (title, active_branch, created_ms) = conn.query_row(
            "SELECT title, active_branch, created_ms FROM session WHERE id = ?1",
            [id],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )?;
        let branches = tree::branches(conn, id, uid)?;
        let mut nodes = Vec::new();
        let mut stmt = conn.prepare(
            "SELECT id, json_valid(meta_json) FROM node WHERE session_id = ?1 ORDER BY id",
        )?;
        let mut rows = stmt.query([id])?;
        while let Some(row) = rows.next()? {
            if nodes.len() >= MAX_ROWS || row.get::<_, Option<bool>>(1)? == Some(false) {
                return Err(invalid("too many nodes or malformed node metadata"));
            }
            let mut node = tree::node(conn, uid, row.get(0)?)?;
            if row.get::<_, Option<bool>>(1)?.is_some() && node.meta.is_none() {
                return Err(invalid("unreadable node metadata"));
            }
            history::collect(conn, &mut node)?;
            nodes.push(node);
        }
        let generations = conn
            .prepare(
                "SELECT id, registry_rev, provider, protocol, model, weights_digest,
                    tokens_in, tokens_out, cache_read, cache_write
             FROM generation WHERE session_id = ?1 ORDER BY id",
            )?
            .query_map([id], |r| {
                Ok(Generation {
                    id: r.get(0)?,
                    registry_rev: r.get(1)?,
                    provider: r.get(2)?,
                    protocol: r.get(3)?,
                    model: r.get(4)?,
                    weights_digest: r.get(5)?,
                    tokens_in: r.get(6)?,
                    tokens_out: r.get(7)?,
                    cache_read: r.get(8)?,
                    cache_write: r.get(9)?,
                })
            })?
            .collect::<rusqlite::Result<_>>()?;
        let state = conn.prepare(
            "SELECT NULL, plugin_id, state_key, value_json FROM session_kv WHERE session_id = ?1
             UNION ALL SELECT p.node_id, p.plugin_id, p.state_key, p.value_json
             FROM plugin_state_patch p JOIN node n ON n.id = p.node_id WHERE n.session_id = ?1
             ORDER BY 1, 2, 3")?
            .query_map([id], |r| Ok(State {
                node: r.get(0)?, plugin: r.get(1)?, key: r.get(2)?, value_json: r.get(3)?,
            }))?.collect::<rusqlite::Result<_>>()?;
        Ok(Self {
            session: uid.into(),
            title,
            active_branch,
            created_ms,
            branches,
            nodes,
            generations,
            state,
        })
    }

    fn insert(
        mut self,
        tx: &Transaction<'_>,
        root: &str,
        files: &[Prepared<'_>],
    ) -> Result<SessionAddr, KernelError> {
        let addr = SessionAddr {
            session: uuid::Uuid::now_v7().to_string(),
            branch: self.active_branch,
        };
        tx.execute(
            "INSERT INTO session (uid, workspace_root, title, active_branch, created_ms)
                    VALUES (?1, ?2, ?3, ?4, ?5)",
            params![addr.session, root, self.title, addr.branch, self.created_ms],
        )?;
        let session = tx.last_insert_rowid();
        let content = store(tx)?;
        for file in files {
            save(&content, file)?;
        }
        let mut gens = HashMap::new();
        for g in self.generations {
            tx.execute(
                "INSERT INTO generation (session_id, registry_rev, provider, protocol, model,
                        weights_digest, tokens_in, tokens_out, cache_read, cache_write)
                        VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)",
                params![
                    session,
                    g.registry_rev,
                    g.provider,
                    g.protocol,
                    g.model,
                    g.weights_digest,
                    g.tokens_in,
                    g.tokens_out,
                    g.cache_read,
                    g.cache_write
                ],
            )?;
            gens.insert(g.id, tx.last_insert_rowid());
        }
        // The writer owns the next row IDs. A historical rollback file refers
        // to its own immutable node, so translate that ID before insertion too.
        let mut id: i64 = tx.query_row("SELECT COALESCE(MAX(id),0) FROM node", [], |r| r.get(0))?;
        let mut ids = HashMap::new();
        for node in &mut self.nodes {
            validate::references(node, |id, _| {
                ids.get(&id).copied().ok_or_else(|| invalid("unknown node"))
            })?;
            id = id
                .checked_add(1)
                .ok_or_else(|| invalid("node ID overflow"))?;
            if node.kind == vf_harness_proto::tree::NodeKind::FileRollback {
                let meta = node
                    .meta
                    .as_mut()
                    .ok_or_else(|| invalid("missing rollback metadata"))?;
                for key in ["anchor_node_id", "tip_node_id"] {
                    if let Some(link) = meta["range"][key].as_i64() {
                        meta["range"][key] = ids
                            .get(&link)
                            .copied()
                            .ok_or_else(|| invalid("missing rollback link"))?
                            .into();
                    }
                }
                if let Some(rows) = meta
                    .get_mut("archived_rollback")
                    .and_then(serde_json::Value::as_array_mut)
                {
                    for row in rows {
                        *row.get_mut("node_id")
                            .ok_or_else(|| invalid("missing rollback owner"))? = id.into();
                    }
                }
            }
            tx.execute("INSERT INTO node (session_id, parent_id, gen_id, kind, call_node_id,
                        call_id, body, meta_json, created_ms, id) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)",
                params![session, node.parent_id, node.gen_id.map(|g| gens[&g]), node.kind.as_str(),
                    node.call_node_id, node.call_id, node.body, node.meta.as_ref().map(ToString::to_string), node.created_ms,id])?;
            ids.insert(node.id, id);
            for b in &node.blobs {
                tx.execute("INSERT INTO node_blob (node_id, slot, recipe_hash, content_hash, mime, byte_len)
                            VALUES (?1,?2,?3,?4,?5,?6)",
                    params![id,b.slot,super::parse_hash(&b.recipe_hash)?.as_bytes().as_slice(),
                        super::parse_hash(&b.content_hash)?.as_bytes().as_slice(),b.mime,i64::try_from(b.byte_len).map_err(|_| invalid("invalid blob length"))?])?;
            }
        }
        for s in self.state {
            if let Some(node) = s.node {
                tx.execute(
                    "INSERT INTO plugin_state_patch (node_id, plugin_id, state_key, value_json)
                            VALUES (?1,?2,?3,?4)",
                    params![ids[&node], s.plugin, s.key, s.value_json],
                )?;
            } else {
                tx.execute(
                    "INSERT INTO session_kv (session_id, plugin_id, state_key, value_json)
                            VALUES (?1,?2,?3,?4)",
                    params![session, s.plugin, s.key, s.value_json],
                )?;
            }
        }
        for b in self.branches {
            tx.execute(
                "INSERT INTO branch (session_id,id,name,head_node_id,rev,updated_ms)
                        VALUES (?1,?2,?3,?4,?5,?6)",
                params![
                    session,
                    b.id,
                    b.name,
                    b.head_node_id.map(|n| ids[&n]),
                    i64::try_from(b.rev).map_err(|_| invalid("invalid branch revision"))?,
                    b.updated_ms
                ],
            )?;
        }
        Ok(addr)
    }
}
