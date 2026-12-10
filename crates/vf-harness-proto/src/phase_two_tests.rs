use std::fmt::Debug;

use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};

use crate::events::{KernelCommand, ServerEvent};
use crate::layout::{StageLayoutRef, StageLayoutState};
use crate::rollback::{
    FileRollbackDiff, FileRollbackDiffRequest, FileRollbackFileRow, FileRollbackMeta,
    FileRollbackPlan, FileRollbackPreflight, FileRollbackResult, FileRollbackUndoPreflight,
    FileRollbackVersion,
};

fn check_wire<T>(wire: Value) -> T
where
    T: Debug + PartialEq + DeserializeOwned + Serialize,
{
    let decoded: T = match serde_json::from_value(wire.clone()) {
        Ok(value) => value,
        Err(error) => panic!("could not decode {wire}: {error}"),
    };
    match serde_json::to_value(&decoded) {
        Ok(encoded) => assert_eq!(encoded, wire),
        Err(error) => panic!("could not encode {decoded:?}: {error}"),
    }
    decoded
}

#[test]
fn stage_layout_references_and_state_match_the_contract() {
    for template in ["default", "focused", "split_compare", "workbench"] {
        check_wire::<StageLayoutRef>(json!({"source": "builtin", "template_id": template}));
    }
    let plugin = json!({
        "source": "plugin", "template_id": "review", "plugin_id": "repo.layouts",
        "content_hash": "3f9a1c2b"
    });
    check_wire::<StageLayoutRef>(plugin.clone());
    assert!(
        serde_json::from_value::<StageLayoutRef>(json!({
            "source": "plugin", "template_id": "review", "plugin_id": "repo.layouts"
        }))
        .is_err()
    );
    check_wire::<StageLayoutState>(json!({
        "saved": plugin,
        "effective": {
            "source": "builtin", "template_id": "default", "folded_panes": [],
            "fallback": {
                "plugin_id": "repo.layouts", "content_hash": "3f9a1c2b",
                "code": "eval_limit", "pointer": "/root/second"
            }
        },
        "preview": null,
        "templates": [
            {"source": "builtin", "template_id": "default", "title": "Default", "eligible": true},
            {"source": "plugin", "template_id": "review", "plugin_id": "repo.layouts",
                "content_hash": "3f9a1c2b", "title": "Review", "eligible": false,
                "ineligible_reason": "missing_composer"}
        ]
    }));
}

#[test]
fn new_commands_and_event_match_the_contract() {
    let addr = json!({"session": "s1", "branch": "main"});
    for wire in [
        json!({
            "type": "set_stage_layout", "addr": addr.clone(), "op": "layout-1",
            "layout": {"source": "builtin", "template_id": "default"}
        }),
        json!({
            "type": "file_rollback", "addr": addr, "op": "rollback-1",
            "plan_id": "rbp_1", "plan_fp": "c2d4",
            "choices": [{"path": "src/lib.rs", "choice": "restore_before"}]
        }),
    ] {
        check_wire::<KernelCommand>(wire);
    }
    let outcomes = json!([
        {"path": "src/lib.rs", "outcome": "restored", "saved_blob_hash": "a41d"},
        {"path": "src/net.rs", "outcome": "failed", "error": "symlink"}
    ]);
    check_wire::<ServerEvent>(json!({
        "type": "file_rollback_settled", "session_uid": "s1", "branch_id": "main",
        "node_id": 845, "outcomes": outcomes.clone()
    }));
    check_wire::<FileRollbackResult>(json!({"record_node_id": 845, "outcomes": outcomes}));
}

#[test]
fn rollback_preflight_covers_conflicts_and_blocked_reads() {
    let range = json!({"anchor_node_id": 812, "tip_node_id": 845, "steps": 6, "first_step": 3});
    check_wire::<FileRollbackPreflight>(json!({"anchor": 812, "tip": 845}));
    check_wire::<FileRollbackUndoPreflight>(json!({"record": 846}));
    for conflict in ["edited_after", "edited_between", "recreated", "removed"] {
        check_wire::<FileRollbackPlan>(json!({
            "kind": "file_rollback_plan", "plan_id": "rbp_1", "plan_fp": "c2d4",
            "range": range.clone(), "blocked": null,
            "files": [
                {"path": "src/net.rs", "change": "modified", "status": "conflict",
                    "conflict": conflict, "default_choice": "keep_current",
                    "call_node_ids": [815, 830], "binary": false,
                    "before": {"hash": "a41d", "bytes": 1843, "lines": 61},
                    "after": {"hash": "71be", "bytes": 2410, "lines": 79},
                    "current": {"hash": "3f9a", "bytes": 2502, "lines": 82, "modified_ms": 1234}},
                {"path": "src/retry.rs", "change": "added", "status": "already_restored",
                    "call_node_ids": [818], "binary": false, "before": null,
                    "after": {"hash": "0b8e", "bytes": 1520, "lines": 58}, "current": null}
            ],
            "untracked": [{"call_node_id": 820, "tool": "bash", "summary": "cargo fmt"}]
        }));
    }
    for blocked in ["run_active", "no_tracked_files"] {
        check_wire::<FileRollbackPlan>(json!({
            "kind": "file_rollback_plan", "plan_id": "rbp_2", "plan_fp": "e018",
            "range": range.clone(), "blocked": blocked, "files": [], "untracked": []
        }));
    }
}

#[test]
fn rollback_diff_and_record_match_the_contract() {
    for version in ["before", "after", "current"] {
        check_wire::<FileRollbackVersion>(json!(version));
    }
    check_wire::<FileRollbackDiffRequest>(json!({
        "plan": "rbp_1", "path": "src/lib.rs", "from": "current", "to": "before"
    }));
    for diff in [
        json!({"too_large": true}),
        json!({"lines": [
            {"kind": "context", "old_ln": 1, "new_ln": 1, "text": "fn example() {"},
            {"kind": "del", "old_ln": 2, "text": "    old()"},
            {"kind": "add", "new_ln": 2, "text": "    new()"}
        ]}),
    ] {
        check_wire::<FileRollbackDiff>(diff);
    }
    check_wire::<FileRollbackMeta>(json!({
        "range": {"anchor_node_id": null, "tip_node_id": 845, "steps": 6, "first_step": 1},
        "plan_fp": "c2d4",
        "files": [{"path": "src/lib.rs", "change": "deleted", "choice": "restore_before",
            "saved_blob_hash": "a41d"}]
    }));
    for (state, outcome) in [
        ("intent", json!("pending")),
        ("done", json!("recreated")),
        ("unknown", Value::Null),
    ] {
        check_wire::<FileRollbackFileRow>(json!({
            "node_id": 846, "path": "src/lib.rs", "state": state, "outcome": outcome
        }));
    }
}
