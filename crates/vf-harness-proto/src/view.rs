//! The declarative page protocol. Manifests are checked before a page is published.

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::expr::{EvalBudget, EvalContext, TemplateSegment, eval_parsed, parse_expr, parse_template};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ViewKind {
    #[default]
    Spec,
    Canvas,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PluginView {
    pub id: String,
    pub title: String,
    #[serde(default)]
    pub kind: ViewKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub param: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub data: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec: Option<ViewSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entrypoint: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ViewSpec {
    pub sections: Vec<ViewNode>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ItemStatus {
    Busy,
    Attention,
    Failed,
    Inactive,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ListLayout {
    #[default]
    Rows,
    Tiles,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum OpenTarget {
    File { path: String },
    Node { id: String },
    Blob { hash: String },
    Url { href: String },
    Page { id: String, param: Option<String> },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ViewAction {
    Invoke { tool: String, args: Option<String> },
    SetLocal { key: String, value: Option<String> },
    Open { target: OpenTarget },
    Compose { text: String },
}

impl ViewAction {
    pub fn is_invoke(&self) -> bool {
        matches!(self, Self::Invoke { .. })
    }

    pub fn opens_url(&self) -> bool {
        matches!(self, Self::Open { target: OpenTarget::Url { .. } })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChoiceOption {
    pub value: String,
    pub label: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ViewNode {
    Section {
        title: Option<String>,
        #[serde(default)]
        collapsible: bool,
        #[serde(default)]
        actions: Vec<ViewNode>,
        #[serde(default)]
        children: Vec<ViewNode>,
    },
    List {
        source: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        key: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        empty: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        group_by: Option<String>,
        #[serde(default)]
        layout: ListLayout,
        template: Box<ViewNode>,
    },
    Item {
        title: String,
        subtitle: Option<String>,
        image: Option<String>,
        status: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        leading: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        value: Option<String>,
        progress: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        progress_text: Option<String>,
        action: Option<ViewAction>,
        trailing: Option<Box<ViewNode>>,
    },
    Field {
        label: String,
        control: Box<ViewNode>,
    },
    Image {
        src: String,
        aspect: Option<String>,
    },
    Toggle {
        value: String,
        on_change: ViewAction,
    },
    Choice {
        value: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        options: Vec<ChoiceOption>,
        #[serde(skip_serializing_if = "Option::is_none")]
        options_source: Option<String>,
        #[serde(default)]
        multiple: bool,
        on_change: ViewAction,
    },
    Number {
        value: String,
        min: Option<f64>,
        max: Option<f64>,
        step: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        unit: Option<String>,
        on_change: ViewAction,
    },
    Input {
        value: String,
        placeholder: Option<String>,
        #[serde(default)]
        multiline: bool,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        mono: bool,
        on_submit: ViewAction,
    },
    Button {
        label: String,
        #[serde(default)]
        primary: bool,
        action: ViewAction,
    },
}

impl ViewNode {
    fn kind(&self) -> &'static str {
        match self {
            Self::Section { .. } => "section",
            Self::List { .. } => "list",
            Self::Item { .. } => "item",
            Self::Field { .. } => "field",
            Self::Image { .. } => "image",
            Self::Toggle { .. } => "toggle",
            Self::Choice { .. } => "choice",
            Self::Number { .. } => "number",
            Self::Input { .. } => "input",
            Self::Button { .. } => "button",
        }
    }
}

#[derive(Debug)]
pub struct ViewValidationError {
    pub pointer: String,
    message: String,
}

impl fmt::Display for ViewValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

type Check = Result<(), ViewValidationError>;

fn invalid(pointer: &str, message: impl ToString) -> ViewValidationError {
    ViewValidationError { pointer: pointer.to_owned(), message: message.to_string() }
}

pub fn validate_view_spec(spec: &ViewSpec) -> Check {
    check_view_tools(spec, |_| false)
}

pub fn check_view_tools(spec: &ViewSpec, costly: impl Fn(&str) -> bool) -> Check {
    if spec.sections.is_empty() {
        return Err(invalid("/sections", "expected at least one section"));
    }
    let mut counts = (0, false);
    for (i, section) in spec.sections.iter().enumerate() {
        check_node(section, &format!("/sections/{i}"), &["section"], 1, &mut counts, &costly)?;
    }
    Ok(())
}

fn check_node(node: &ViewNode, path: &str, allowed: &[&str], depth: usize,
    counts: &mut (usize, bool), costly: &impl Fn(&str) -> bool) -> Check {
    counts.0 += 1;
    if depth > 4 || counts.0 > 2000 || !allowed.contains(&node.kind()) {
        return Err(invalid(path, format!("{} is not allowed here", node.kind())));
    }
    let child = |node, suffix: &str, allowed: &[&str], counts: &mut (usize, bool)| {
        check_node(node, &format!("{path}/{suffix}"), allowed, depth + 1, counts, costly)
    };
    let action = |action: &ViewAction, field: &str| {
        check_action(action, &format!("{path}/{field}"), costly)
    };
    let binding = |s: &str, field: &str| {
        parse_expr(s, &EvalBudget::default())
            .map(|_| ()).map_err(|err| invalid(&format!("{path}/{field}"), err))
    };
    let text = |s: Option<&str>, field: &str| {
        s.map_or(Ok(()), |s| parts(s).map(|_| ()).map_err(|e| invalid(&format!("{path}/{field}"), e)))
    };
    match node {
        ViewNode::Section { title, actions, children, .. } => {
            text(title.as_deref(), "title")?;
            if actions.len() > 3 {
                return Err(invalid(&format!("{path}/actions"), "expected at most three actions"));
            }
            for (i, control) in actions.iter().enumerate() {
                child(control, &format!("actions/{i}"), &["button", "choice", "toggle"], counts)?;
            }
            for (i, node) in children.iter().enumerate() {
                child(node, &format!("children/{i}"), &["list", "item", "field", "image", "input"], counts)?;
            }
        }
        ViewNode::List { source, key, empty, group_by, template, .. } => {
            binding(source, "source")?;
            for (expr, name) in [(key, "key"), (group_by, "group_by")] {
                if let Some(expr) = expr { binding(expr, name)?; }
            }
            text(empty.as_deref(), "empty")?;
            child(template, "template", &["item"], counts)?;
            if let ViewNode::Item { title, .. } = template.as_ref()
                && !parts(title).is_ok_and(|p| p.iter().any(|s| matches!(s, TemplateSegment::Expr(_))))
            {
                return Err(invalid(&format!("{path}/template/title"), "expected a data binding"));
            }
        }
        ViewNode::Item { title, subtitle, image, status, leading, value, progress, progress_text, action: click, trailing } => {
            for (value, field) in [(Some(title.as_str()), "title"), (subtitle.as_deref(), "subtitle"),
                (image.as_deref(), "image"), (status.as_deref(), "status"), (leading.as_deref(), "leading"),
                (value.as_deref(), "value"), (progress_text.as_deref(), "progress_text")] {
                text(value, field)?;
            }
            if let Some(status) = status && !status.contains('{')
                && !matches!(status.as_str(), "busy" | "attention" | "failed" | "inactive")
            {
                return Err(invalid(&format!("{path}/status"), "unknown item status"));
            }
            if let Some(value) = progress { binding(value, "progress")?; }
            if let Some(click) = click { action(click, "action")?; }
            if let Some(control) = trailing {
                child(control, "trailing", &["toggle", "number", "button", "choice"], counts)?;
            }
        }
        ViewNode::Field { label, control } => {
            text(Some(label), "label")?;
            child(control, "control", &["toggle", "choice", "number", "input", "button"], counts)?;
        }
        ViewNode::Image { src, aspect } => {
            text(Some(src), "src")?;
            if aspect.as_deref().is_some_and(|s| image_aspect(s).is_none()) {
                return Err(invalid(&format!("{path}/aspect"), "expected a positive width:height ratio"));
            }
        }
        ViewNode::Toggle { value, on_change } => {
            binding(value, "value")?;
            action(on_change, "on_change")?;
        }
        ViewNode::Choice { value, options, options_source, on_change, .. } => {
            binding(value, "value")?;
            if let Some(source) = options_source {
                binding(source, "options_source")?;
            } else if options.is_empty() {
                return Err(invalid(&format!("{path}/options"), "expected at least one option"));
            }
            action(on_change, "on_change")?;
        }
        ViewNode::Number { value, min, max, step, unit, on_change } => {
            binding(value, "value")?;
            for (bound, name) in [(min, "min"), (max, "max"), (step, "step")] {
                if bound.is_some_and(|n| !n.is_finite() || name == "step" && n <= 0.0) {
                    return Err(invalid(&format!("{path}/{name}"), "invalid numeric bound"));
                }
            }
            if min.zip(*max).is_some_and(|(lo, hi)| lo >= hi) {
                return Err(invalid(&format!("{path}/max"), "expected max greater than min"));
            }
            text(unit.as_deref(), "unit")?;
            action(on_change, "on_change")?;
        }
        ViewNode::Input { value, placeholder, on_submit, .. } => {
            binding(value, "value")?;
            text(placeholder.as_deref(), "placeholder")?;
            action(on_submit, "on_submit")?;
        }
        ViewNode::Button { label, primary, action: click } => {
            text(Some(label), "label")?;
            if *primary && std::mem::replace(&mut counts.1, true) {
                return Err(invalid(&format!("{path}/primary"), "only one primary button is allowed"));
            }
            action(click, "action")?;
        }
    }
    Ok(())
}

fn check_action(action: &ViewAction, path: &str, costly: &impl Fn(&str) -> bool) -> Check {
    let expr = |value: &str, field: &str| parse_expr(value, &EvalBudget::default())
        .map(|_| ()).map_err(|e| invalid(&format!("{path}/{field}"), e));
    let text = |value: &str, field: &str| parts(value)
        .map(|_| ()).map_err(|e| invalid(&format!("{path}/{field}"), e));
    match action {
        ViewAction::Invoke { tool, args } => {
            if tool.is_empty() || costly(tool) {
                return Err(invalid(&format!("{path}/tool"), "expected a tool that can run from a page"));
            }
            args.as_deref().map_or(Ok(()), |s| expr(s, "args"))
        }
        ViewAction::SetLocal { key, value } => {
            if key.trim().is_empty() { return Err(invalid(&format!("{path}/key"), "expected a local key")); }
            value.as_deref().map_or(Ok(()), |s| expr(s, "value"))
        }
        ViewAction::Compose { text: value } => text(value, "text"),
        ViewAction::Open { target } => match target {
            OpenTarget::Url { href } => {
                text(href, "target/href")?;
                if !href.contains('{') && !web_url(href) {
                    return Err(invalid(&format!("{path}/target/href"), "expected an HTTP or HTTPS URL"));
                }
                Ok(())
            }
            OpenTarget::File { path } => text(path, "target/path"),
            OpenTarget::Node { id } => text(id, "target/id"),
            OpenTarget::Blob { hash } => text(hash, "target/hash"),
            OpenTarget::Page { id, param } => {
                if id.trim().is_empty() {
                    return Err(invalid(&format!("{path}/target/id"), "expected a page id"));
                }
                param.as_deref().map_or(Ok(()), |s| text(s, "target/param"))
            }
        },
    }
}

pub fn valid_canvas_entry(entry: &str) -> bool {
    entry.strip_prefix("surfaces/").is_some_and(|path| {
        path.ends_with(".html") && !path.contains("..") && path.split('/').all(|part| {
            !matches!(part, "" | "." | "..") && part.bytes().all(|c| c.is_ascii_alphanumeric() || b"-_.".contains(&c))
        })
    })
}

pub fn web_url(value: &str) -> bool {
    value.get(..7).is_some_and(|p| p.eq_ignore_ascii_case("http://"))
        || value.get(..8).is_some_and(|p| p.eq_ignore_ascii_case("https://"))
}

pub fn image_aspect(value: &str) -> Option<f32> {
    let (w, h) = value.split_once(':')?;
    let ratio = w.parse::<u32>().ok()? as f32 / h.parse::<u32>().ok()? as f32;
    (ratio.is_finite() && ratio > 0.0).then_some(ratio)
}

// The page syntax accepts {field} as shorthand for a document binding.
fn parts(s: &str) -> Result<Vec<TemplateSegment>, crate::expr::EvalError> {
    let template = s.replace("${", "{").replace('{', "${");
    let budget = EvalBudget::default();
    match parse_template(&template, &budget) {
        Ok(parsed) => Ok(parsed),
        Err(_) => {
            let mut rest = template.as_str();
            let mut qualified = String::new();
            while let Some((prefix, after)) = rest.split_once("${") {
                qualified.push_str(prefix);
                qualified.push_str("${");
                if after.trim_start().starts_with(|c: char| c.is_ascii_alphabetic()) {
                    qualified.push_str("$doc.");
                }
                rest = after;
            }
            qualified.push_str(rest);
            parse_template(&qualified, &budget)
        }
    }
}

pub fn view_text(s: &str, ctx: &EvalContext<'_>) -> Option<String> {
    let mut out = String::new();
    for part in parts(s).ok()? {
        match part {
            TemplateSegment::Literal(text) => out.push_str(&text),
            TemplateSegment::Expr(expr) => {
                let value = eval_parsed(&expr, ctx, &EvalBudget::default()).ok()?;
                match value {
                    Value::Null => return None,
                    Value::String(s) if s.trim().is_empty() => return None,
                    Value::String(s) => out.push_str(&s),
                    value => out.push_str(&value.to_string()),
                }
            }
        }
        if out.len() > EvalBudget::default().max_string_len { return None; }
    }
    Some(out)
}

pub fn validate_view_title(title: &str, parameterized: bool) -> Result<(), &'static str> {
    if title.trim().is_empty() { return Err("empty_title"); }
    if ["sessions", "tree", "chat", "compare", "inspector", "default", "focused transcript",
        "split compare", "workbench", "details", "changes"].iter().any(|word| word.eq_ignore_ascii_case(title.trim()))
    {
        return Err("reserved_title");
    }
    if title.contains(['{', '}']) && (!parameterized || parts(title).is_err()) {
        return Err("invalid_title_binding");
    }
    Ok(())
}

impl PluginView {
    pub fn has_resolved_param_title(&self, ctx: &EvalContext<'_>) -> bool {
        self.param.is_none() || !self.title.contains('{')
            || view_text(&self.title, ctx).is_some_and(|title| !title.trim().is_empty())
    }

    pub fn resolved_title<'a>(&'a self, ctx: &EvalContext<'_>) -> std::borrow::Cow<'a, str> {
        if self.param.is_none() { return self.title.as_str().into(); }
        if let Some(title) = view_text(&self.title, ctx).filter(|s| !s.trim().is_empty()) {
            return title.trim().to_owned().into();
        }
        let prefix: String = parts(&self.title).unwrap_or_default().into_iter().filter_map(|part| {
            match part { TemplateSegment::Literal(text) => Some(text), _ => None }
        }).collect();
        if prefix.trim().is_empty() { self.id.as_str().into() } else { prefix.trim().to_owned().into() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn rejects_nodes_outside_the_page_matrix() {
        let button = json!({"kind":"button", "label":"Go", "primary":true,
            "action":{"kind":"compose","text":"Go"}});
        let toggle = json!({"kind":"toggle","value":"true","on_change":{"kind":"set_local","key":"show"}});
        let item = json!({"kind":"item","title":"{$item.name}"});
        let list = json!({"kind":"list","source":"$doc.items","template":item});
        for (section, pointer) in [
            (json!({"kind":"section","children":[{"kind":"section"}]}), "/sections/0/children/0"),
            (json!({"kind":"section","children":[button]}), "/sections/0/children/0"),
            (json!({"kind":"section","children":[toggle]}), "/sections/0/children/0"),
            (json!({"kind":"section","children":[{"kind":"list","source":"$doc.items","template":list}]}), "/sections/0/children/0/template"),
            (json!({"kind":"section","children":[{"kind":"list","source":"$doc.items","template":{"kind":"item","title":"Static"}}]}),
                "/sections/0/children/0/template/title"),
            (json!({"kind":"section","actions":[button,button,button,button]}), "/sections/0/actions"),
            (json!({"kind":"section","actions":[button,button]}), "/sections/0/actions/1/primary"),
        ] {
            let spec = serde_json::from_value(json!({"sections":[section]})).unwrap();
            assert_eq!(validate_view_spec(&spec).unwrap_err().pointer, pointer);
        }
    }

    #[test]
    fn validates_choice_sources_numeric_bounds_and_page_targets() {
        let validate_control = |control| {
            let spec = serde_json::from_value(json!({"sections":[{"kind":"section","children":[
                {"kind":"field","label":"Setting","control":control}
            ]}]})).unwrap();
            validate_view_spec(&spec).map_err(|error| error.pointer)
        };
        let local = json!({"kind":"set_local","key":"setting"});
        let mut choice = json!({"kind":"choice","value":"$local.setting","on_change":local});
        assert!(validate_control(choice.clone()).unwrap_err().ends_with("/options"));
        choice["options_source"] = json!("$doc.choices");
        assert!(validate_control(choice).is_ok());
        let mut number = json!({"kind":"number","value":"1","min":1,"max":1,"on_change":local});
        assert!(validate_control(number.clone()).unwrap_err().ends_with("/max"));
        number["max"] = json!(2);
        number["step"] = json!(0);
        assert!(validate_control(number).unwrap_err().ends_with("/step"));
        let button = json!({"kind":"button","label":"Open","action":{
            "kind":"open","target":{"kind":"page","id":" "}
        }});
        assert!(validate_control(button).unwrap_err().ends_with("/target/id"));
    }

    #[test]
    fn drilldown_titles_resolve_and_fall_back() {
        let mut view: PluginView = serde_json::from_value(json!({
            "id":"recipe", "title":"Recipe {recipe.name}", "param":"id"
        })).unwrap();
        let local = json!({});
        let doc = json!({"recipe":{"name":"Studio light"}});
        let ctx = EvalContext { doc: &doc, local: &local, item: None };
        let missing = EvalContext { doc: &Value::Null, ..ctx };
        assert_eq!(view.resolved_title(&ctx), "Recipe Studio light");
        assert_eq!(view.resolved_title(&missing), "Recipe");
        view.title = "{recipe.name}".into();
        assert_eq!(view.resolved_title(&missing), "recipe");
        assert!(validate_view_title(&view.title, false).is_err());
    }
}
