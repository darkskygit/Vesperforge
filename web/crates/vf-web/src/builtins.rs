use std::collections::BTreeMap;

use vf_harness_proto::ext::Origin;
use vf_harness_proto::view::{ViewSpec, validate_view_spec};

const READ_CARD_JSON: &str = r#"{
  "version": 1,
  "slot": {"slot": "render_tool", "name": "read"},
  "local": {"open": false},
  "root": {"kind": "col", "gap": 6, "children": [
    {"kind": "row", "gap": 8, "align": "center", "children": [
      {"kind": "icon", "name": "file", "tone": "muted"},
      {"kind": "button", "label": "${$doc.path}", "tone": "muted",
       "action": {"kind": "open", "target_kind": "file", "target_expr": "$doc.path"}},
      {"kind": "badge", "label": "L${$doc.start}-${$doc.end} of ${$doc.total_lines}", "tone": "muted"},
      {"kind": "badge", "label": "truncated", "tone": "warning", "when": "$doc.truncated"}
    ]},
    {"kind": "disclosure", "bind_local": "open", "title": "Preview", "default_open": false,
     "child": {"kind": "scroll", "max_height": 320,
       "child": {"kind": "code", "content": "${$doc.content}", "language": "${$doc.language}"}}}
  ]}
}"#;

const EDIT_CARD_JSON: &str = r#"{
  "version": 1,
  "slot": {"slot": "render_tool", "name": "edit"},
  "local": {},
  "root": {"kind": "col", "gap": 6, "children": [
    {"kind": "row", "gap": 8, "align": "center", "children": [
      {"kind": "icon", "name": "pencil", "tone": "muted"},
      {"kind": "button", "label": "${$doc.path}", "tone": "muted",
       "action": {"kind": "open", "target_kind": "file", "target_expr": "$doc.path"}},
      {"kind": "badge", "label": "+${$doc.added}", "tone": "success"},
      {"kind": "badge", "label": "-${$doc.removed}", "tone": "danger"}
    ]},
    {"kind": "scroll", "max_height": 480,
     "child": {"kind": "diff", "before": "${$doc.before}", "after": "${$doc.after}", "path": "${$doc.path}"}}
  ]}
}"#;

const WRITE_CARD_JSON: &str = r#"{
  "version": 1,
  "slot": {"slot": "render_tool", "name": "write"},
  "local": {"open": false},
  "root": {"kind": "col", "gap": 6, "children": [
    {"kind": "row", "gap": 8, "align": "center", "children": [
      {"kind": "icon", "name": "file-plus", "tone": "muted"},
      {"kind": "button", "label": "${$doc.path}", "tone": "muted",
       "action": {"kind": "open", "target_kind": "file", "target_expr": "$doc.path"}},
      {"kind": "badge", "label": "created", "tone": "success", "when": "$doc.created"},
      {"kind": "badge", "label": "overwritten", "tone": "warning", "when": "!$doc.created"},
      {"kind": "badge", "label": "${$doc.bytes} bytes", "tone": "muted"}
    ]},
    {"kind": "disclosure", "bind_local": "open", "title": "Content", "default_open": false,
     "when": "$doc.created",
     "child": {"kind": "scroll", "max_height": 320,
       "child": {"kind": "code", "content": "${$doc.after}", "language": "${$doc.language}"}}},
    {"kind": "scroll", "max_height": 480, "when": "!$doc.created",
     "child": {"kind": "diff", "before": "${$doc.before}", "after": "${$doc.after}", "path": "${$doc.path}"}}
  ]}
}"#;

const BASH_CARD_JSON: &str = r#"{
  "version": 1,
  "slot": {"slot": "render_tool", "name": "bash"},
  "local": {"stream": "stdout"},
  "root": {"kind": "col", "gap": 6, "children": [
    {"kind": "code", "content": "$ ${$doc.command}", "language": "shell"},
    {"kind": "row", "gap": 8, "align": "center", "children": [
      {"kind": "badge", "label": "exit ${$doc.exit_code}", "tone": "success", "when": "$doc.ok"},
      {"kind": "badge", "label": "exit ${$doc.exit_code}", "tone": "danger", "when": "!$doc.ok"},
      {"kind": "text", "value": "${$doc.duration_ms} ms", "tone": "muted"},
      {"kind": "badge", "label": "${$doc.policy}", "tone": "muted"},
      {"kind": "badge", "label": "output truncated", "tone": "warning", "when": "$doc.truncated"}
    ]},
    {"kind": "tabs", "bind_local": "stream", "tabs": [
      {"id": "stdout", "label": "stdout",
       "content": {"kind": "scroll", "max_height": 360,
         "child": {"kind": "code", "content": "${$doc.stdout}", "language": "text"}}},
      {"id": "stderr", "label": "stderr",
       "content": {"kind": "scroll", "max_height": 360,
         "child": {"kind": "code", "content": "${$doc.stderr}", "language": "text"}}}
    ]}
  ]}
}"#;

const READ_ACTIONS_JSON: &str = r#"{
  "version": 1,
  "slot": {"slot": "tool_card_actions", "name": "read"},
  "local": {},
  "root": {"kind": "row", "gap": 4, "children": [
    {"kind": "button", "label": "Copy path", "tone": "muted",
     "action": {"kind": "copy", "text_expr": "$doc.path"}}
  ]}
}"#;

const EDIT_ACTIONS_JSON: &str = r#"{
  "version": 1,
  "slot": {"slot": "tool_card_actions", "name": "edit"},
  "local": {},
  "root": {"kind": "row", "gap": 4, "children": [
    {"kind": "button", "label": "Copy path", "tone": "muted",
     "action": {"kind": "copy", "text_expr": "$doc.path"}}
  ]}
}"#;

const WRITE_ACTIONS_JSON: &str = r#"{
  "version": 1,
  "slot": {"slot": "tool_card_actions", "name": "write"},
  "local": {},
  "root": {"kind": "row", "gap": 4, "children": [
    {"kind": "button", "label": "Copy path", "tone": "muted",
     "action": {"kind": "copy", "text_expr": "$doc.path"}}
  ]}
}"#;

const BASH_ACTIONS_JSON: &str = r#"{
  "version": 1,
  "slot": {"slot": "tool_card_actions", "name": "bash"},
  "local": {},
  "root": {"kind": "row", "gap": 4, "children": [
    {"kind": "button", "label": "Copy command", "tone": "muted",
     "action": {"kind": "copy", "text_expr": "$doc.command"}}
  ]}
}"#;

/// Declarative `ViewSpec` registration owned by a plugin or `Origin::Core`.
#[derive(Clone, Debug, PartialEq)]
pub struct RegisteredViewSpec {
    pub plugin_id: String,
    pub content_hash: String,
    pub origin: Origin,
    pub view_id: String,
    pub title: String,
    pub spec: ViewSpec,
}

/// Registry of built-in `Origin::Core` tool cards and action contributions.
#[derive(Clone, Debug)]
pub struct BuiltinCardRegistry {
    tool_cards: BTreeMap<String, RegisteredViewSpec>,
    tool_actions: BTreeMap<String, RegisteredViewSpec>,
}

impl Default for BuiltinCardRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl BuiltinCardRegistry {
    /// Parses and validates all four built-in tool cards and their action bars.
    pub fn new() -> Self {
        let mut tool_cards = BTreeMap::new();
        for (name, raw) in [
            ("read", READ_CARD_JSON),
            ("edit", EDIT_CARD_JSON),
            ("write", WRITE_CARD_JSON),
            ("bash", BASH_CARD_JSON),
        ] {
            if let Ok(spec) = serde_json::from_str::<ViewSpec>(raw)
                && validate_view_spec(&spec).is_ok()
            {
                tool_cards.insert(
                    name.to_owned(),
                    RegisteredViewSpec {
                        plugin_id: format!("core.tool.{name}"),
                        content_hash: "core0000".to_owned(),
                        origin: Origin::Core,
                        view_id: name.to_owned(),
                        title: name.to_owned(),
                        spec,
                    },
                );
            }
        }

        let mut tool_actions = BTreeMap::new();
        for (name, raw) in [
            ("read", READ_ACTIONS_JSON),
            ("edit", EDIT_ACTIONS_JSON),
            ("write", WRITE_ACTIONS_JSON),
            ("bash", BASH_ACTIONS_JSON),
        ] {
            if let Ok(spec) = serde_json::from_str::<ViewSpec>(raw)
                && validate_view_spec(&spec).is_ok()
            {
                tool_actions.insert(
                    name.to_owned(),
                    RegisteredViewSpec {
                        plugin_id: format!("core.actions.{name}"),
                        content_hash: "core0000".to_owned(),
                        origin: Origin::Core,
                        view_id: name.to_owned(),
                        title: name.to_owned(),
                        spec,
                    },
                );
            }
        }

        Self {
            tool_cards,
            tool_actions,
        }
    }

    pub fn tool_card(&self, name: &str) -> Option<&RegisteredViewSpec> {
        self.tool_cards.get(name)
    }

    pub fn tool_actions(&self, name: &str) -> Option<&RegisteredViewSpec> {
        self.tool_actions.get(name)
    }

    pub fn all_specs(&self) -> Vec<&RegisteredViewSpec> {
        self.tool_cards
            .values()
            .chain(self.tool_actions.values())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_builtin_tool_cards_and_actions_pass_validate_view_spec() {
        let reg = BuiltinCardRegistry::new();
        for tool in ["read", "edit", "write", "bash"] {
            let card = reg.tool_card(tool);
            assert!(card.is_some(), "missing built-in card for {tool}");
            if let Some(entry) = card {
                assert_eq!(validate_view_spec(&entry.spec), Ok(()));
                assert_eq!(entry.origin, Origin::Core);
            }

            let actions = reg.tool_actions(tool);
            assert!(actions.is_some(), "missing built-in actions for {tool}");
            if let Some(entry) = actions {
                assert_eq!(validate_view_spec(&entry.spec), Ok(()));
                assert_eq!(entry.origin, Origin::Core);
            }
        }
    }
}
