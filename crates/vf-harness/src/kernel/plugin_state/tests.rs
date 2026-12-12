//! Storage and conflict checks for scoped plugin state.

use std::path::Path;

use crate::ext::state::{MAX_SCOPE_BYTES, StatePatch, StateSnapshot};
use crate::kernel::{KernelError, db, lock::ProcLock};
use rusqlite::{Connection, params};
use serde_json::{Value, json};

use super::{AppendBoundary, snapshot};

const SESSION: i64 = 1;
const OTHER_SESSION: i64 = 2;
const PLUGIN: &str = "test.counter";
const OTHER_PLUGIN: &str = "test.other";

fn open(dir: &Path) -> Connection {
    let mut conn = db::open(&dir.join("harness.sqlite")).unwrap();
    let lock = ProcLock::acquire(&dir.join("locks"), "plugin-state-test").unwrap();
    db::ensure_schema(&mut conn, &lock).unwrap();
    conn
}

fn seed(conn: &mut Connection) {
    db::write_tx(conn, |tx| {
        tx.execute_batch(
            "INSERT INTO session (id, uid, workspace_root, created_ms)
               VALUES (1, 'first', '/workspace', 1), (2, 'second', '/workspace', 1);",
        )?;
        Ok(())
    })
    .unwrap();
}

fn append(conn: &Connection, session: i64, parent: Option<i64>) -> Result<i64, KernelError> {
    conn.execute(
        "INSERT INTO node (session_id, parent_id, kind, created_ms)
         VALUES (?1, ?2, 'tool_result', 1)",
        params![session, parent],
    )?;
    Ok(conn.last_insert_rowid())
}

fn patch(wire: Value) -> StatePatch {
    serde_json::from_value(wire).unwrap()
}

fn read(conn: &Connection, session: i64, head: Option<i64>, plugin: &str) -> Value {
    serde_json::to_value(snapshot(conn, session, head, plugin).unwrap()).unwrap()
}

fn commit(
    conn: &mut Connection,
    session: i64,
    parent: Option<i64>,
    plugin: &str,
    wire: Value,
) -> i64 {
    let mutations = patch(wire);
    db::write_tx(conn, |tx| {
        let seen = snapshot(tx, session, parent, plugin)?;
        let prepared = AppendBoundary::prepare(tx, session, parent, plugin, &seen, &mutations)?;
        let node = append(tx, session, parent)?;
        prepared.apply(node)?;
        Ok(node)
    })
    .unwrap()
}

#[test]
fn historical_reads_follow_ancestry_and_preserve_tombstones() {
    let dir = tempfile::tempdir().unwrap();
    let mut conn = open(dir.path());
    seed(&mut conn);

    let shared = commit(
        &mut conn,
        SESSION,
        None,
        PLUGIN,
        json!([
            {"scope": "branch", "op": "set", "key": "mode", "value": "base"},
            {"scope": "branch", "op": "set", "key": "nullable", "value": "base"},
            {"scope": "session", "op": "set", "key": "theme", "value": "dark"}
        ]),
    );
    let left = commit(
        &mut conn,
        SESSION,
        Some(shared),
        PLUGIN,
        json!([
            {"scope": "branch", "op": "delete", "key": "mode"},
            {"scope": "branch", "op": "set", "key": "nullable", "value": null},
            {"scope": "session", "op": "set", "key": "theme", "value": "light"}
        ]),
    );
    let right = commit(
        &mut conn,
        SESSION,
        Some(shared),
        PLUGIN,
        json!([{"scope": "branch", "op": "set", "key": "mode", "value": "right"}]),
    );
    let left_tail = db::write_tx(&mut conn, |tx| append(tx, SESSION, Some(left))).unwrap();

    assert_eq!(
        read(&conn, SESSION, Some(shared), PLUGIN),
        json!({"branch": {"mode": "base", "nullable": "base"}, "session": {"theme": "light"}}),
    );
    assert_eq!(
        read(&conn, SESSION, Some(left_tail), PLUGIN),
        json!({"branch": {"nullable": null}, "session": {"theme": "light"}}),
    );
    assert_eq!(
        read(&conn, SESSION, Some(right), PLUGIN),
        json!({"branch": {"mode": "right", "nullable": "base"}, "session": {"theme": "light"}}),
    );
    assert_eq!(
        read(&conn, SESSION, None, PLUGIN),
        json!({"branch": {}, "session": {"theme": "light"}}),
    );
}

#[test]
fn plugin_and_session_state_remain_isolated_after_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let mut conn = open(dir.path());
    seed(&mut conn);

    let state = |n| {
        json!([
            {"scope": "branch", "op": "set", "key": "count", "value": n},
            {"scope": "session", "op": "set", "key": "count", "value": n}
        ])
    };
    let first = commit(&mut conn, SESSION, None, PLUGIN, state(1));
    let second = commit(&mut conn, SESSION, Some(first), OTHER_PLUGIN, state(2));
    let separate = commit(&mut conn, OTHER_SESSION, None, PLUGIN, state(3));
    drop(conn);
    let conn = open(dir.path());

    for (session, at, plugin, expected) in [
        (SESSION, second, PLUGIN, 1),
        (SESSION, second, OTHER_PLUGIN, 2),
        (OTHER_SESSION, separate, PLUGIN, 3),
    ] {
        assert_eq!(
            read(&conn, session, Some(at), plugin),
            json!({"branch": {"count": expected}, "session": {"count": expected}}),
        );
    }
    assert_eq!(
        read(&conn, OTHER_SESSION, Some(separate), OTHER_PLUGIN),
        json!({"branch": {}, "session": {}}),
    );
}

#[test]
fn state_rejects_foreign_read_points_and_historical_write_targets() {
    let dir = tempfile::tempdir().unwrap();
    let mut conn = open(dir.path());
    seed(&mut conn);
    let shared = commit(
        &mut conn,
        SESSION,
        None,
        PLUGIN,
        json!([{"scope": "branch", "op": "set", "key": "key", "value": 1}]),
    );

    assert!(snapshot(&conn, OTHER_SESSION, Some(shared), PLUGIN).is_err());
    assert!(snapshot(&conn, SESSION, Some(i64::MAX), PLUGIN).is_err());
    assert!(snapshot(&conn, i64::MAX, None, PLUGIN).is_err());

    let change = patch(json!([
        {"scope": "branch", "op": "set", "key": "new_key", "value": 2},
        {"scope": "session", "op": "set", "key": "new_key", "value": 2}
    ]));
    for target in ["ancestor", "foreign", "wrong parent", "missing"] {
        let result = db::write_tx(&mut conn, |tx| {
            let boundary = AppendBoundary::prepare(
                tx,
                SESSION,
                None,
                PLUGIN,
                &StateSnapshot::default(),
                &change,
            )?;
            let foreign = append(tx, OTHER_SESSION, None)?;
            let node = match target {
                "ancestor" => shared,
                "foreign" => foreign,
                "wrong parent" => append(tx, SESSION, Some(shared))?,
                _ => i64::MAX,
            };
            boundary.apply(node)
        });
        assert!(result.is_err(), "{target}");
        assert_eq!(
            read(&conn, SESSION, Some(shared), PLUGIN),
            json!({"branch": {"key": 1}, "session": {}}),
        );
    }
}

#[test]
fn failed_state_write_rolls_back_the_node_and_both_state_tables() {
    let dir = tempfile::tempdir().unwrap();
    let mut conn = open(dir.path());
    seed(&mut conn);
    conn.execute_batch(
        "CREATE TRIGGER reject_fixture_session_state BEFORE INSERT ON session_kv
         BEGIN SELECT RAISE(ABORT, 'fixture rejects state'); END;",
    )
    .unwrap();

    let change = patch(json!([
        {"scope": "branch", "op": "set", "key": "key", "value": 1},
        {"scope": "session", "op": "set", "key": "key", "value": 1}
    ]));
    let result = db::write_tx(&mut conn, |tx| {
        let boundary = AppendBoundary::prepare(
            tx,
            SESSION,
            None,
            PLUGIN,
            &StateSnapshot::default(),
            &change,
        )?;
        let node = append(tx, SESSION, None)?;
        boundary.apply(node)
    });
    assert!(matches!(result, Err(KernelError::Db(_))));
    let rows: (i64, i64, i64) = conn
        .query_row(
            "SELECT (SELECT count(*) FROM node),
                    (SELECT count(*) FROM plugin_state_patch),
                    (SELECT count(*) FROM session_kv)",
            [],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .unwrap();
    assert_eq!(rows, (0, 0, 0));
}

#[test]
fn another_connection_sees_node_and_state_only_after_commit() {
    let dir = tempfile::tempdir().unwrap();
    let mut writer = open(dir.path());
    seed(&mut writer);
    let reader = open(dir.path());
    let change = patch(json!([
        {"scope": "branch", "op": "set", "key": "key", "value": 1},
        {"scope": "session", "op": "set", "key": "key", "value": 1}
    ]));

    let node = db::write_tx(&mut writer, |tx| {
        let boundary = AppendBoundary::prepare(
            tx,
            SESSION,
            None,
            PLUGIN,
            &StateSnapshot::default(),
            &change,
        )?;
        let node = append(tx, SESSION, None)?;
        boundary.apply(node)?;

        assert!(snapshot(&reader, SESSION, Some(node), PLUGIN).is_err());
        assert_eq!(
            read(&reader, SESSION, None, PLUGIN),
            json!({"branch": {}, "session": {}}),
        );
        Ok(node)
    })
    .unwrap();
    assert_eq!(
        read(&reader, SESSION, Some(node), PLUGIN),
        json!({"branch": {"key": 1}, "session": {"key": 1}}),
    );
}

#[test]
fn session_deletion_applies_across_branches_without_rewinding() {
    let dir = tempfile::tempdir().unwrap();
    let mut conn = open(dir.path());
    seed(&mut conn);
    let previous = commit(
        &mut conn,
        SESSION,
        None,
        PLUGIN,
        json!([
            {"scope": "branch", "op": "set", "key": "key", "value": 1},
            {"scope": "session", "op": "set", "key": "key", "value": null}
        ]),
    );
    assert_eq!(
        read(&conn, SESSION, Some(previous), PLUGIN),
        json!({"branch": {"key": 1}, "session": {"key": null}}),
    );

    let next = commit(
        &mut conn,
        SESSION,
        Some(previous),
        PLUGIN,
        json!([{"scope": "session", "op": "delete", "key": "key"}]),
    );
    for at in [previous, next] {
        assert_eq!(
            read(&conn, SESSION, Some(at), PLUGIN),
            json!({"branch": {"key": 1}, "session": {}}),
        );
    }
}

#[test]
fn stale_keys_reject_the_whole_patch_and_disjoint_keys_can_commit() {
    let dir = tempfile::tempdir().unwrap();
    let mut conn = open(dir.path());
    seed(&mut conn);

    let previous = commit(
        &mut conn,
        SESSION,
        None,
        PLUGIN,
        json!([
            {"scope": "branch", "op": "set", "key": "count", "value": 1},
            {"scope": "session", "op": "set", "key": "count", "value": 1}
        ]),
    );
    let seen = snapshot(&conn, SESSION, Some(previous), PLUGIN).unwrap();
    let current = commit(
        &mut conn,
        SESSION,
        Some(previous),
        PLUGIN,
        json!([
            {"scope": "branch", "op": "set", "key": "count", "value": 2},
            {"scope": "session", "op": "set", "key": "count", "value": 2}
        ]),
    );

    for scope in ["branch", "session"] {
        let change = patch(json!([
            {"scope": "branch", "op": "set", "key": "new", "value": "discarded"},
            {"scope": scope, "op": "delete", "key": "count"},
        ]));
        let error = db::write_tx(&mut conn, |tx| {
            let prepared =
                AppendBoundary::prepare(tx, SESSION, Some(current), PLUGIN, &seen, &change)?;
            prepared.apply(append(tx, SESSION, Some(current))?)
        })
        .unwrap_err();
        assert_eq!(error.code(), "state_conflict", "{scope}");
    }

    let unrelated = patch(json!([
        {"scope": "session", "op": "set", "key": "new", "value": 3}
    ]));
    let later = db::write_tx(&mut conn, |tx| {
        let prepared =
            AppendBoundary::prepare(tx, SESSION, Some(current), PLUGIN, &seen, &unrelated)?;
        let node = append(tx, SESSION, Some(current))?;
        prepared.apply(node)?;
        Ok(node)
    })
    .unwrap();
    assert_eq!(later, current + 1);
    assert_eq!(
        read(&conn, SESSION, Some(later), PLUGIN),
        json!({"branch": {"count": 2}, "session": {"count": 2, "new": 3}}),
    );
}

#[test]
fn scope_limits_include_accumulated_keys_and_json_encoding() {
    let dir = tempfile::tempdir().unwrap();
    let mut conn = open(dir.path());
    seed(&mut conn);

    // The quotes, key and punctuation in {"a":""} cost eight bytes.
    // The compact encoder escapes each newline as two bytes.
    let fills_scope = "\n".repeat((MAX_SCOPE_BYTES - 8) / 2);
    let parent = commit(
        &mut conn,
        SESSION,
        None,
        PLUGIN,
        json!([
            {"scope": "branch", "op": "set", "key": "a", "value": fills_scope},
            {"scope": "session", "op": "set", "key": "a", "value": fills_scope},
        ]),
    );
    let seen = snapshot(&conn, SESSION, Some(parent), PLUGIN).unwrap();
    for scope in ["branch", "session"] {
        let extra = patch(json!([{"scope": scope, "op": "set", "key": "b", "value": 1}]));
        let error = db::write_tx(&mut conn, |tx| {
            let prepared =
                AppendBoundary::prepare(tx, SESSION, Some(parent), PLUGIN, &seen, &extra)?;
            prepared.apply(append(tx, SESSION, Some(parent))?)
        })
        .unwrap_err();
        assert_eq!(error.code(), "state_limit", "{scope}");
    }

    let replacement = commit(
        &mut conn,
        SESSION,
        Some(parent),
        PLUGIN,
        json!([
            {"scope": "branch", "op": "delete", "key": "a"},
            {"scope": "branch", "op": "set", "key": "b", "value": 1}
        ]),
    );
    assert_eq!(
        read(&conn, SESSION, Some(replacement), PLUGIN)["branch"],
        json!({"b": 1})
    );
}

#[test]
fn rpc_patches_reject_unknown_fields_duplicate_keys_and_invalid_values() {
    for wire in [
        json!([{"scope": "global", "op": "delete", "key": "x"}]),
        json!([{"scope": "branch", "op": "delete", "key": ""}]),
        json!([{"scope": "branch", "op": "delete", "key": "é".repeat(65)}]),
        json!([{"scope": "branch", "op": "delete", "key": "line\nbreak"}]),
        json!([{"scope": "branch", "op": "delete", "key": "x", "value": null}]),
        json!([{"scope": "branch", "op": "delete", "key": "x", "plugin_id": OTHER_PLUGIN}]),
        json!([{"scope": "branch", "op": "delete", "key": "x", "node_id": 17}]),
        json!([{"scope": "session", "op": "set", "key": "x"}]),
        json!([{"scope": "session", "op": "set", "key": "x", "value": "a".repeat(MAX_SCOPE_BYTES)}]),
        json!([
            {"scope": "session", "op": "delete", "key": "x"},
            {"scope": "session", "op": "set", "key": "x", "value": 1}
        ]),
    ] {
        assert!(serde_json::from_value::<StatePatch>(wire).is_err());
    }

    let wire = json!([
        {"scope": "branch", "op": "set", "key": "x", "value": null},
        {"scope": "session", "op": "delete", "key": "x"}
    ]);
    assert_eq!(serde_json::to_value(patch(wire.clone())).unwrap(), wire);
    assert!(StatePatch::default().is_empty());
}

#[test]
fn rejected_second_response_leaves_the_first_response_and_receipt_committed() {
    for (scope, other_scope) in [("branch", "session"), ("session", "branch")] {
        for (second_key, error_code) in [("a", "state_conflict"), ("b", "state_limit")] {
            let dir = tempfile::tempdir().unwrap();
            let mut conn = open(dir.path());
            seed(&mut conn);
            let seen = snapshot(&conn, SESSION, None, PLUGIN).unwrap();
            let full = "a".repeat(MAX_SCOPE_BYTES - 8);
            let first = patch(json!([
                {"scope": scope, "op": "set", "key": "a", "value": full},
                {"scope": other_scope, "op": "set", "key": "accepted", "value": true}
            ]));
            let second = patch(json!([
                {"scope": other_scope, "op": "set", "key": "stray", "value": true},
                {"scope": scope, "op": "set", "key": second_key, "value": false}
            ]));

            let (first_node, receipt) = db::write_tx(&mut conn, |tx| {
                // Both responses are valid against the original RPC snapshot.
                AppendBoundary::prepare(tx, SESSION, None, PLUGIN, &seen, &second)?;

                let prepared = AppendBoundary::prepare(tx, SESSION, None, PLUGIN, &seen, &first)?;
                let first_node = append(tx, SESSION, None)?;
                prepared.apply(first_node)?;

                match AppendBoundary::prepare(tx, SESSION, Some(first_node), PLUGIN, &seen, &second)
                {
                    Err(KernelError::Rejected { code, .. }) => {
                        assert_eq!(code, error_code, "{scope}")
                    }
                    Err(err) => return Err(err),
                    Ok(_) => panic!("second response should fail with {error_code} in {scope}"),
                }

                let receipt = append(tx, SESSION, Some(first_node))?;
                Ok((first_node, receipt))
            })
            .unwrap();

            let state = read(&conn, SESSION, Some(receipt), PLUGIN);
            assert_eq!(state[scope], json!({"a": full}));
            assert_eq!(state[other_scope], json!({"accepted": true}));
            let branch_nodes: Vec<i64> = conn
                .prepare("SELECT node_id FROM plugin_state_patch ORDER BY node_id")
                .unwrap()
                .query_map([], |row| row.get(0))
                .unwrap()
                .collect::<rusqlite::Result<_>>()
                .unwrap();
            assert_eq!(branch_nodes, vec![first_node]);
            assert_eq!(receipt, first_node + 1);
        }
    }
}
