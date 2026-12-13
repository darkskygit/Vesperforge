use std::collections::BTreeMap;
use std::sync::OnceLock;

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
  "local": {"path_in_header": false},
  "root": {"kind": "col", "gap": 0, "children": [
    {"kind": "row", "gap": 8, "align": "center", "when": "!$local.path_in_header", "children": [
      {"kind": "icon", "name": "pencil", "tone": "muted"},
      {"kind": "button", "label": "${$doc.path}", "tone": "muted",
       "action": {"kind": "open", "target_kind": "file", "target_expr": "$doc.path"}},
      {"kind": "badge", "label": "+${$doc.added}", "tone": "success"},
      {"kind": "badge", "label": "-${$doc.removed}", "tone": "danger"}
    ]},
    {"kind": "disclosure", "bind_local": "diff_open", "title": "Diff", "default_open": true,
     "child": {"kind": "scroll", "max_height": 480,
       "child": {"kind": "diff", "before": "${$doc.before}", "after": "${$doc.after}"}}}
  ]}
}"#;

const WRITE_CARD_JSON: &str = r#"{
  "version": 1,
  "slot": {"slot": "render_tool", "name": "write"},
  "local": {"open": false, "path_in_header": false},
  "root": {"kind": "col", "gap": 0, "children": [
    {"kind": "row", "gap": 8, "align": "center", "children": [
      {"kind": "icon", "name": "file-plus", "tone": "muted", "when": "!$local.path_in_header"},
      {"kind": "button", "label": "${$doc.path}", "tone": "muted", "when": "!$local.path_in_header",
       "action": {"kind": "open", "target_kind": "file", "target_expr": "$doc.path"}},
      {"kind": "badge", "label": "created", "tone": "success", "when": "$doc.created"},
      {"kind": "badge", "label": "overwritten", "tone": "warning", "when": "!$doc.created"},
      {"kind": "badge", "label": "${$doc.bytes} bytes", "tone": "muted"}
    ]},
    {"kind": "disclosure", "bind_local": "open", "title": "Content", "default_open": false,
     "when": "$doc.created",
     "child": {"kind": "scroll", "max_height": 320,
       "child": {"kind": "code", "content": "${$doc.after}", "language": "${$doc.language}"}}},
    {"kind": "disclosure", "bind_local": "diff_open", "title": "Diff", "default_open": true,
     "when": "!$doc.created",
     "child": {"kind": "scroll", "max_height": 480,
       "child": {"kind": "diff", "before": "${$doc.before}", "after": "${$doc.after}"}}}
  ]}
}"#;

pub(crate) fn turn_change_spec(diff: bool) -> &'static ViewSpec {
    static DIFF: OnceLock<ViewSpec> = OnceLock::new();
    static CONTENT: OnceLock<ViewSpec> = OnceLock::new();
    let (spec, source) = if diff {
        (
            &DIFF,
            r#"{
      "slot": {"slot": "render_tool", "name": "edit"},
      "root": {"kind": "scroll", "max_height": 240,
        "child": {"kind": "diff", "before": "${$doc.before}", "after": "${$doc.after}"}}
    }"#,
        )
    } else {
        (
            &CONTENT,
            r#"{
      "slot": {"slot": "render_tool", "name": "write"},
      "root": {"kind": "scroll", "max_height": 240,
        "child": {"kind": "code", "content": "${$doc.after}", "language": "${$doc.language}"}}
    }"#,
        )
    };
    spec.get_or_init(|| serde_json::from_str(source).expect("turn change view"))
}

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
    use crate::view_renderer::{ViewRenderEnv, render_view_spec};
    use serde_json::json;
    use vf_gpui::layout::Rect;
    use vf_gpui::scene::{DrawCommand, ICON_STROKE, IconId, SceneBuilder};
    use vf_gpui::text::CachedTextMeasurer;
    use vf_gpui::theme::{ThemeMode, ThemeTokenStore};

    #[test]
    fn host_icons_are_paths() {
        let registry = BuiltinCardRegistry::new();
        let theme = ThemeTokenStore::from_embedded();
        let measurer = CachedTextMeasurer::new();
        let bounds = Rect::new(0.0, 0.0, 480.0, 320.0);
        let doc = json!({
            "path": "fixture.txt", "created": true, "bytes": 8,
            "language": "text", "start": 1, "end": 1, "total_lines": 1,
            "before": "before", "after": "after", "added": 1, "removed": 1
        });
        let render = |spec: &ViewSpec, origin, local: &serde_json::Value| {
            let mut scene = SceneBuilder::new(bounds.w, bounds.h, 2.0);
            let mut actions = Vec::new();
            render_view_spec(
                spec,
                bounds,
                &mut ViewRenderEnv {
                    instance_id: "fixture-control",
                    origin,
                    doc: &doc,
                    local,
                    theme: &theme,
                    mode: ThemeMode::Light,
                    measurer: &measurer,
                    slot_height: bounds.h,
                    approval_open: false,
                    popover_inert: false,
                    action_sink: &mut actions,
                },
                &mut scene,
            )
            .unwrap();
            scene.finish()
        };

        let old_markers = [
            "[b]", "[=]", "(o)", "(v)", "[+]", "[f]", "[e]", ">", "v", "...",
        ];
        for (tool, icon) in [
            ("read", IconId::File),
            ("edit", IconId::Pencil),
            ("write", IconId::FilePlus),
        ] {
            let card = registry.tool_card(tool).unwrap();
            let frame = render(&card.spec, card.origin, &json!({"open": false}));
            let path_icon = frame
                .commands
                .iter()
                .find_map(|command| match command {
                    DrawCommand::Icon {
                        id, rect, stroke, ..
                    } if *id == icon => {
                        assert_eq!((rect.w, rect.h, *stroke), (16.0, 16.0, ICON_STROKE));
                        Some(rect)
                    }
                    _ => None,
                })
                .expect("tool card path icon");
            let label_center = frame
                .commands
                .iter()
                .find_map(|command| match command {
                    DrawCommand::Text {
                        text,
                        y,
                        line_height,
                        ..
                    } if text == "fixture.txt" => Some(*y + *line_height * 0.5),
                    _ => None,
                })
                .expect("tool card path label");
            assert_eq!(path_icon.y + path_icon.h * 0.5, label_center);
            assert!(!frame.commands.iter().any(|command| matches!(
                command, DrawCommand::Text { text, .. } if old_markers.contains(&text.as_str())
            )));
            if tool != "edit" {
                assert!(frame.commands.iter().any(|command| matches!(
                    command,
                    DrawCommand::Icon {
                        id: IconId::ChevRight,
                        ..
                    }
                )));
            }
        }

        let spec: ViewSpec = serde_json::from_value(json!({
            "version": 1,
            "slot": { "slot": "sidebar_right" },
            "local": { "choice": "code" },
            "root": { "kind": "select", "bind_local": "choice", "options": [
                { "value": "code", "label": "[+]" }
            ] }
        }))
        .unwrap();
        let frame = render(&spec, Origin::Project, &json!({"choice": "code"}));
        assert!(frame.commands.iter().any(|command| matches!(
            command,
            DrawCommand::Icon {
                id: IconId::ChevDown,
                ..
            }
        )));
        assert!(
            frame
                .commands
                .iter()
                .any(|command| matches!(command, DrawCommand::Text { text, .. } if text == "[+]"))
        );
        assert!(
            frame
                .hit_regions
                .iter()
                .any(|region| region.action == "view:cycle_select")
        );
    }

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
