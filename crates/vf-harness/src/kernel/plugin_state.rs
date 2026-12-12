//! Read and commit the calling plugin's branch and session state.

use rusqlite::{Connection, Transaction, params};
use serde_json::Value;

use crate::ext::state::{StateMutation, StatePatch, StateScope, StateSnapshot, scope_fits};

use super::KernelError;

// A single statement pins one SQLite read snapshot for both scopes. Node ids increase along
// the parent chain, so the largest matching ancestor id wins even if its value is a tombstone.
const SNAPSHOT: &str = "
WITH RECURSIVE
    target(id) AS (
        SELECT id FROM session WHERE id = ?1 AND (?2 IS NULL OR EXISTS (
            SELECT 1 FROM node WHERE id = ?2 AND session_id = ?1
        ))
    ),
    ancestors(id, parent_id) AS (
        SELECT id, parent_id FROM node WHERE id = ?2 AND session_id = ?1
        UNION ALL
        SELECT n.id, n.parent_id FROM ancestors a JOIN node n ON n.id = a.parent_id
        WHERE n.session_id = ?1
    ),
    latest(state_key, node_id) AS (
        SELECT p.state_key, MAX(p.node_id) FROM ancestors a
        CROSS JOIN plugin_state_patch p ON p.node_id = a.id AND p.plugin_id = ?3
        GROUP BY p.state_key
    )
SELECT NULL, NULL, NULL FROM target
UNION ALL
SELECT 0, p.state_key, p.value_json FROM latest l
JOIN plugin_state_patch p
    ON p.node_id = l.node_id AND p.plugin_id = ?3 AND p.state_key = l.state_key
WHERE p.value_json IS NOT NULL
UNION ALL
SELECT 1, kv.state_key, kv.value_json
FROM target JOIN session_kv kv ON kv.session_id = target.id AND kv.plugin_id = ?3
";

/// Read branch state at the chosen session node alongside current session state.
/// A missing read point means the branch has no history.
pub(super) fn snapshot(
    conn: &Connection,
    session_id: i64,
    as_of: Option<i64>,
    plugin_id: &str,
) -> Result<StateSnapshot, KernelError> {
    let mut stmt = conn.prepare_cached(SNAPSHOT)?;
    let mut rows = stmt.query(params![session_id, as_of, plugin_id])?;
    let mut found = false;
    let mut state = StateSnapshot::default();
    while let Some(row) = rows.next()? {
        let scope = match row.get::<_, Option<i64>>(0)? {
            None => {
                found = true;
                continue;
            }
            Some(0) => &mut state.branch,
            Some(1) => &mut state.session,
            Some(_) => unreachable!("snapshot query uses fixed scope names"),
        };
        let key = row.get(1)?;
        let raw: String = row.get(2)?;
        let value = serde_json::from_str(&raw)
            .map_err(|_| KernelError::Invalid("invalid JSON in stored plugin state".to_owned()))?;
        scope.insert(key, value);
    }
    if !found {
        return Err(KernelError::NotFound(
            "plugin state read point in the session".to_owned(),
        ));
    }
    Ok(state)
}

/// A validated state patch for a node that the current write transaction is about to append.
pub(super) struct AppendBoundary<'a> {
    // This borrow keeps the source transaction alive through apply.
    tx: &'a Connection,
    session_id: i64,
    parent: Option<i64>,
    plugin_id: &'a str,
    patch: &'a StatePatch,
    previous_node: Option<i64>,
}

impl<'a> AppendBoundary<'a> {
    /// Check the keys the plugin changed against the snapshot it received. Concurrent changes
    /// to other keys commute. Check the merged scope sizes while holding the same write lock
    /// that will guard the node append.
    pub(super) fn prepare(
        tx: &'a Transaction<'_>,
        session_id: i64,
        parent: Option<i64>,
        plugin_id: &'a str,
        seen: &StateSnapshot,
        patch: &'a StatePatch,
    ) -> Result<Self, KernelError> {
        let mut current = snapshot(tx, session_id, parent, plugin_id)?;
        for mutation in patch.mutations() {
            let (scope, key) = mutation.target();
            let map = current.scope_mut(scope);
            if map.get(key) != seen.scope(scope).get(key) {
                return Err(KernelError::Rejected {
                    code: "state_conflict",
                    message: "a plugin state key changed while the request ran",
                });
            }
            match mutation {
                StateMutation::Set { value, .. } => {
                    map.insert(key.to_owned(), value.clone());
                }
                StateMutation::Delete { .. } => {
                    map.remove(key);
                }
            }
        }
        if !scope_fits(&current.branch) || !scope_fits(&current.session) {
            return Err(KernelError::Rejected {
                code: "state_limit",
                message: "plugin state exceeds the scope limit",
            });
        }

        let previous_node = tx.query_row("SELECT MAX(id) FROM node", [], |row| row.get(0))?;
        Ok(Self {
            tx,
            session_id,
            parent,
            plugin_id,
            patch,
            previous_node,
        })
    }

    /// Attach branch rows to the freshly appended node and settle session rows in the same
    /// transaction. The host must propagate database errors so all effects roll back together.
    pub(super) fn apply(self, node_id: i64) -> Result<(), KernelError> {
        let valid = self.tx.query_row(
            "SELECT EXISTS (
                SELECT 1 FROM node
                WHERE id = ?1 AND session_id = ?2 AND parent_id IS ?3
            )",
            params![node_id, self.session_id, self.parent],
            |row| row.get::<_, bool>(0),
        )?;
        if !valid
            || self
                .previous_node
                .is_some_and(|previous| node_id <= previous)
        {
            return Err(KernelError::Invalid(
                "plugin state requires a newly appended node at its commit point".to_owned(),
            ));
        }

        for mutation in self.patch.mutations() {
            let (scope, key) = mutation.target();
            let value = match mutation {
                StateMutation::Set { value, .. } => Some(Value::to_string(value)),
                StateMutation::Delete { .. } => None,
            };
            match (scope, value) {
                (StateScope::Branch, value) => {
                    self.tx.execute(
                        "INSERT INTO plugin_state_patch (node_id, plugin_id, state_key, value_json)
                         VALUES (?1, ?2, ?3, ?4)",
                        params![node_id, self.plugin_id, key, value],
                    )?;
                }
                (StateScope::Session, Some(value)) => {
                    self.tx.execute(
                        "INSERT INTO session_kv (session_id, plugin_id, state_key, value_json)
                         VALUES (?1, ?2, ?3, ?4)
                         ON CONFLICT (session_id, plugin_id, state_key)
                         DO UPDATE SET value_json = excluded.value_json",
                        params![self.session_id, self.plugin_id, key, value],
                    )?;
                }
                (StateScope::Session, None) => {
                    self.tx.execute(
                        "DELETE FROM session_kv WHERE session_id = ?1 AND plugin_id = ?2 AND state_key = ?3",
                        params![self.session_id, self.plugin_id, key],
                    )?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
