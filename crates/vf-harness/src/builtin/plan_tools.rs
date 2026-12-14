//! Plan tools: `update_plan` keeps the branch plan and `ask_user` asks a person one structured
//! question. The kernel commits `update_plan` with its receipt and answers `ask_user` itself, so
//! neither runs a tool body.

use std::collections::HashSet;

use serde::Deserialize;
use serde_json::{Value, json};
use vf_harness_proto::plan::{
    AskUserAnswer, AskUserOption, AskUserQuestion, PlanItem, PlanSnapshot, PlanStatus,
};
use vf_harness_proto::tree::ExecClass;

use crate::ext::{BoxFuture, Tool, ToolCtx, ToolOutput, ToolSpec};

/// Plugin id of the plan tools.
pub(crate) const PLAN_TOOLS: &str = "core.plan";
/// Name of the tool that replaces the branch plan.
pub(crate) const UPDATE_PLAN: &str = "update_plan";
/// Name of the tool that asks a person and waits for the answer.
pub(crate) const ASK_USER: &str = "ask_user";

/// The result of `ask_user` where no person can answer.
pub(crate) const ASK_USER_UNAVAILABLE: &str =
    "ask_user is unavailable in team or non-interactive runs. State your assumptions and continue.";

const MAX_PLAN_ITEMS: usize = 24;
const MAX_ITEM_TITLE: usize = 240;
const MAX_QUESTION: usize = 500;
const MIN_OPTIONS: usize = 2;
const MAX_OPTIONS: usize = 4;

/// `update_plan(title?, summary?, items, ready_to_implement?)`: the whole plan of the branch.
pub(crate) struct UpdatePlan(ToolSpec);

impl UpdatePlan {
    pub(crate) fn new() -> Self {
        Self(ToolSpec {
            name: UPDATE_PLAN.to_owned(),
            description: "Replace the plan of this branch with an ordered checklist, a title and \
                a summary, or only a title and a summary. Keep at most one item in_progress. A \
                plan with no items, title or summary clears it. Set ready_to_implement when the \
                plan is ready for review."
                .to_owned(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "title": { "type": "string" },
                    "summary": { "type": "string" },
                    "items": {
                        "type": "array",
                        "maxItems": MAX_PLAN_ITEMS,
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": { "type": "string" },
                                "title": { "type": "string" },
                                "status": {
                                    "type": "string",
                                    "enum": ["pending", "in_progress", "completed", "skipped"]
                                }
                            },
                            "required": ["title", "status"],
                            "additionalProperties": false
                        }
                    },
                    "ready_to_implement": { "type": "boolean" }
                },
                "additionalProperties": false
            }),
            // It writes nothing but the receipt of its own call, so it never asks.
            class: ExecClass::Read,
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawItem {
    #[serde(default)]
    id: Option<String>,
    title: String,
    status: PlanStatus,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPlan {
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    summary: Option<String>,
    #[serde(default)]
    items: Vec<RawItem>,
    #[serde(default)]
    ready_to_implement: bool,
}

/// The checked arguments of one `update_plan` call. Every item has an id.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PlanArgs {
    pub title: Option<String>,
    pub summary: Option<String>,
    pub items: Vec<PlanItem>,
    pub ready_to_implement: bool,
}

fn non_empty(text: Option<String>) -> Option<String> {
    text.map(|text| text.trim().to_owned())
        .filter(|text| !text.is_empty())
}

impl PlanArgs {
    pub(crate) fn parse(args: &Value) -> Result<Self, String> {
        let raw: RawPlan = serde_json::from_value(args.clone()).map_err(|err| err.to_string())?;
        if raw.items.len() > MAX_PLAN_ITEMS {
            return Err(format!("a plan has at most {MAX_PLAN_ITEMS} items"));
        }
        let mut ids = HashSet::new();
        let mut items = Vec::with_capacity(raw.items.len());
        for (index, item) in raw.items.into_iter().enumerate() {
            let title = item.title.trim().to_owned();
            if title.is_empty() || title.chars().count() > MAX_ITEM_TITLE {
                return Err(format!(
                    "item {} needs a title of 1 to {MAX_ITEM_TITLE} characters",
                    index + 1
                ));
            }
            let id = non_empty(item.id).unwrap_or_else(|| (index + 1).to_string());
            if !ids.insert(id.clone()) {
                return Err(format!("item id {id} is used twice"));
            }
            items.push(PlanItem {
                id,
                title,
                status: item.status,
            });
        }
        let working = items
            .iter()
            .filter(|item| item.status == PlanStatus::InProgress)
            .count();
        if working > 1 {
            return Err("keep at most one item in_progress".to_owned());
        }
        Ok(Self {
            title: non_empty(raw.title),
            summary: non_empty(raw.summary),
            items,
            ready_to_implement: raw.ready_to_implement,
        })
    }

    pub(crate) fn to_value(&self) -> Value {
        let mut out = json!({ "items": self.items, "ready_to_implement": self.ready_to_implement });
        if let Some(title) = &self.title {
            out["title"] = json!(title);
        }
        if let Some(summary) = &self.summary {
            out["summary"] = json!(summary);
        }
        out
    }

    /// The plan this call commits in the receipt `node` on `branch`.
    pub(crate) fn snapshot(&self, branch: &str, node: i64) -> PlanSnapshot {
        PlanSnapshot {
            title: self.title.clone(),
            summary: self.summary.clone(),
            items: self.items.clone(),
            branch_id: branch.to_owned(),
            updated_node_id: node,
            ready_to_implement: self.ready_to_implement,
        }
    }

    /// The result the model reads.
    pub(crate) fn receipt(&self) -> String {
        if self.items.is_empty() && self.title.is_none() && self.summary.is_none() {
            return "Plan cleared.".to_owned();
        }
        let done = self
            .items
            .iter()
            .filter(|item| item.status == PlanStatus::Completed)
            .count();
        format!("Plan updated: {done} of {} items completed.", self.items.len())
    }
}

impl Tool for UpdatePlan {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn freeze_args(&self, args: Value) -> Result<Value, String> {
        PlanArgs::parse(&args).map(|plan| plan.to_value())
    }

    fn call<'a>(&'a self, _: Value, _: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async { ToolOutput::error("update_plan is committed by the kernel") })
    }
}

/// `ask_user(question, options, multiple?, allow_custom?, placeholder?)`: one question for the
/// person, answered with `AnswerUser`.
pub(crate) struct AskUser(ToolSpec);

impl AskUser {
    pub(crate) fn new() -> Self {
        Self(ToolSpec {
            name: ASK_USER.to_owned(),
            description: "Ask the person one short question with two to four options and wait \
                for the answer. Use it only when a choice blocks the work."
                .to_owned(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "question": { "type": "string" },
                    "options": {
                        "type": "array",
                        "minItems": MIN_OPTIONS,
                        "maxItems": MAX_OPTIONS,
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": { "type": "string" },
                                "label": { "type": "string" },
                                "detail": { "type": "string" },
                                "recommended": { "type": "boolean" }
                            },
                            "required": ["id", "label"],
                            "additionalProperties": false
                        }
                    },
                    "multiple": { "type": "boolean" },
                    "allow_custom": { "type": "boolean" },
                    "placeholder": { "type": "string" }
                },
                "required": ["question", "options"],
                "additionalProperties": false
            }),
            // It reads nothing and writes nothing, so it never asks for approval.
            class: ExecClass::Read,
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawOption {
    id: String,
    label: String,
    #[serde(default)]
    detail: Option<String>,
    #[serde(default)]
    recommended: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawQuestion {
    question: String,
    options: Vec<RawOption>,
    #[serde(default)]
    multiple: bool,
    #[serde(default)]
    allow_custom: bool,
    #[serde(default)]
    placeholder: Option<String>,
}

/// The checked question of one `ask_user` call.
pub(crate) fn parse_question(args: &Value) -> Result<AskUserQuestion, String> {
    let raw: RawQuestion = serde_json::from_value(args.clone()).map_err(|err| err.to_string())?;
    let question = raw.question.trim().to_owned();
    if question.is_empty() || question.chars().count() > MAX_QUESTION {
        return Err(format!("the question needs 1 to {MAX_QUESTION} characters"));
    }
    if !(MIN_OPTIONS..=MAX_OPTIONS).contains(&raw.options.len()) {
        return Err(format!("offer {MIN_OPTIONS} to {MAX_OPTIONS} options"));
    }
    let mut ids = HashSet::new();
    let options = raw
        .options
        .into_iter()
        .map(|option| {
            let id = option.id.trim().to_owned();
            let label = option.label.trim().to_owned();
            if id.is_empty() || label.is_empty() || !ids.insert(id.clone()) {
                return Err("each option needs its own id and a label".to_owned());
            }
            Ok(AskUserOption {
                id,
                label,
                detail: non_empty(option.detail),
                recommended: option.recommended,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(AskUserQuestion {
        question,
        options,
        multiple: raw.multiple,
        allow_custom: raw.allow_custom,
        placeholder: non_empty(raw.placeholder),
    })
}

/// Checks `answer` against the frozen `question`: it picks only its options, each once, one at
/// most unless the question takes several, writes text only where the question takes it, and
/// says something.
pub(crate) fn check_answer(question: &AskUserQuestion, answer: &AskUserAnswer) -> Result<(), String> {
    if !question.multiple && answer.selected.len() > 1 {
        return Err("the question takes one option".to_owned());
    }
    let mut picked = HashSet::new();
    for id in &answer.selected {
        if !question.options.iter().any(|option| option.id == *id) || !picked.insert(id) {
            return Err(format!("the question has no option {id}"));
        }
    }
    let text = answer.custom_text.as_deref().map(str::trim).filter(|text| !text.is_empty());
    if text.is_some() && !question.allow_custom {
        return Err("the question takes no text".to_owned());
    }
    if answer.selected.is_empty() && text.is_none() {
        return Err("pick an option or skip the question".to_owned());
    }
    Ok(())
}

/// The result the model reads for an answer or a skip.
pub(crate) fn answer_receipt(answer: &AskUserAnswer, skipped: bool) -> String {
    let mut out = json!({ "selected": [], "skipped": skipped });
    if !skipped {
        out["selected"] = json!(answer.selected);
        if let Some(text) = answer.custom_text.as_deref().map(str::trim).filter(|t| !t.is_empty()) {
            out["custom_text"] = json!(text);
        }
    }
    out.to_string()
}

impl Tool for AskUser {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn freeze_args(&self, args: Value) -> Result<Value, String> {
        parse_question(&args).and_then(|question| {
            serde_json::to_value(question).map_err(|err| err.to_string())
        })
    }

    fn call<'a>(&'a self, _: Value, _: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async { ToolOutput::error("ask_user is answered by a person") })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn update_plan_checks_items_and_fills_ids() {
        let plan = PlanArgs::parse(&json!({
            "title": " Ship ",
            "items": [
                {"title": "Read code", "status": "completed"},
                {"id": "b", "title": "Write it", "status": "in_progress"},
            ],
        }))
        .unwrap();
        assert_eq!(plan.title.as_deref(), Some("Ship"));
        assert_eq!(plan.items[0].id, "1");
        assert_eq!(plan.items[1].id, "b");
        assert_eq!(PlanArgs::parse(&plan.to_value()).unwrap(), plan);
        assert!(PlanArgs::parse(&json!({"items": []})).unwrap().items.is_empty());
        let prose = PlanArgs::parse(&json!({"title": "Only text"})).unwrap();
        assert!(prose.items.is_empty() && prose.title.is_some());
        assert_eq!(PlanArgs::parse(&json!({})).unwrap().receipt(), "Plan cleared.");

        let too_many: Vec<Value> = (0..25)
            .map(|i| json!({"title": format!("step {i}"), "status": "pending"}))
            .collect();
        let refused = [
            json!({"items": too_many}),
            json!({"items": [
                {"title": "a", "status": "in_progress"},
                {"title": "b", "status": "in_progress"},
            ]}),
            json!({"items": [{"title": "  ", "status": "pending"}]}),
            json!({"items": [{"title": "x".repeat(241), "status": "pending"}]}),
            json!({"items": [
                {"id": "a", "title": "a", "status": "pending"},
                {"id": "a", "title": "b", "status": "pending"},
            ]}),
            json!({"items": [{"title": "a", "status": "doing"}]}),
            json!({"items": [], "owner": "me"}),
            json!({"items": "steps"}),
        ];
        for args in refused {
            assert!(PlanArgs::parse(&args).is_err(), "{args}");
        }
    }

    #[test]
    fn ask_user_checks_the_question_and_the_answer() {
        let question = parse_question(&json!({
            "question": " Which store? ",
            "options": [
                {"id": "pg", "label": "Postgres", "recommended": true},
                {"id": "lite", "label": "SQLite"},
            ],
        }))
        .unwrap();
        assert_eq!(question.question, "Which store?");
        assert!(!question.allow_custom && !question.multiple);
        let frozen = AskUser::new().freeze_args(json!({
            "question": "Which store?",
            "options": [{"id": "pg", "label": "Postgres"}, {"id": "lite", "label": "SQLite"}],
            "allow_custom": true,
        }))
        .unwrap();
        assert_eq!(parse_question(&frozen).unwrap().allow_custom, true);

        let answer = |selected: &[&str], text: Option<&str>| AskUserAnswer {
            selected: selected.iter().map(|s| (*s).to_owned()).collect(),
            custom_text: text.map(str::to_owned),
        };
        assert!(check_answer(&question, &answer(&["pg"], None)).is_ok());
        for bad in [
            answer(&["pg", "lite"], None),
            answer(&["mysql"], None),
            answer(&[], Some("mine")),
            answer(&[], None),
            answer(&[], Some("  ")),
        ] {
            assert!(check_answer(&question, &bad).is_err(), "{bad:?}");
        }
        let open = parse_question(&json!({
            "question": "Pick any",
            "options": [{"id": "a", "label": "A"}, {"id": "b", "label": "B"}],
            "multiple": true,
            "allow_custom": true,
        }))
        .unwrap();
        assert!(check_answer(&open, &answer(&["a", "b"], Some("and C"))).is_ok());
        assert!(check_answer(&open, &answer(&["a", "a"], None)).is_err());

        let option = |i: usize| json!({"id": format!("o{i}"), "label": "x"});
        for args in [
            json!({"question": "q", "options": [option(0)]}),
            json!({"question": "q", "options": (0..5).map(option).collect::<Vec<_>>()}),
            json!({"question": "", "options": [option(0), option(1)]}),
            json!({"question": "x".repeat(501), "options": [option(0), option(1)]}),
            json!({"question": "q", "options": [option(0), option(0)]}),
            json!({"question": "q", "options": [option(0), {"id": "o1", "label": " "}]}),
            json!({"question": "q", "options": [option(0), option(1)], "extra": 1}),
            json!({"questions": [{"question": "q"}]}),
        ] {
            assert!(parse_question(&args).is_err(), "{args}");
        }
        assert_eq!(
            answer_receipt(&answer(&["pg"], None), true),
            r#"{"selected":[],"skipped":true}"#
        );
        assert_eq!(
            serde_json::from_str::<Value>(&answer_receipt(&answer(&["pg"], Some(" soon ")), false))
                .unwrap(),
            json!({"selected": ["pg"], "custom_text": "soon", "skipped": false})
        );
    }
}
