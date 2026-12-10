//! Evaluate compiled declarative guard rules without running plugin code.

use std::sync::Arc;

use serde::Serialize;
use serde_json::Value;
use vf_harness_proto::expr::{EvalBudget, EvalContext, Expr, eval_parsed};
use vf_harness_proto::ext::L0Rule;

use super::reload::PluginGate;
use super::{GuardInput, ToolDecision, ToolGuard, Verdict};

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct RuleMatch {
    pub plugin_id: String,
    pub rule_id: String,
    pub decision: ToolDecision,
    pub reason: String,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct TryReport {
    pub decision: ToolDecision,
    pub matches: Vec<RuleMatch>,
}

impl TryReport {
    pub(crate) fn empty() -> Self {
        Self {
            decision: ToolDecision::Allow,
            matches: Vec::new(),
        }
    }

    pub(crate) fn extend(&mut self, report: Self) {
        self.decision = self.decision.max(report.decision);
        self.matches.extend(report.matches);
    }
}

pub(crate) struct Rules {
    plugin_id: String,
    entries: Vec<(L0Rule, Expr)>,
}

impl Rules {
    pub(crate) fn new(plugin_id: String, rules: Vec<L0Rule>, predicates: Vec<Expr>) -> Self {
        let mut entries: Vec<_> = rules.into_iter().zip(predicates).collect();
        entries.sort_by_key(|(rule, _)| rule.order);
        Self { plugin_id, entries }
    }

    pub(crate) fn evaluate(
        &self,
        point: Option<&str>,
        tool: Option<&str>,
        doc: &Value,
    ) -> (TryReport, bool) {
        let mut report = TryReport::empty();
        let mut failed = false;
        let context = EvalContext {
            doc,
            local: &Value::Null,
            item: None,
        };
        for (rule, expression) in &self.entries {
            if point.is_some_and(|point| rule.point != point)
                || rule.tool.as_deref().is_some_and(|name| Some(name) != tool)
            {
                continue;
            }
            let (decision, reason) = match eval_parsed(expression, &context, &EvalBudget::default())
            {
                Ok(Value::Bool(false)) => continue,
                Ok(Value::Bool(true)) => (
                    rule.decision,
                    rule.reason.clone().unwrap_or_else(|| rule.id.clone()),
                ),
                Ok(_) => {
                    failed = true;
                    (
                        ToolDecision::Deny,
                        "rule predicate must return a boolean".into(),
                    )
                }
                Err(err) => {
                    failed = true;
                    (ToolDecision::Deny, err.to_string())
                }
            };
            report.decision = report.decision.max(decision);
            report.matches.push(RuleMatch {
                plugin_id: self.plugin_id.clone(),
                rule_id: rule.id.clone(),
                decision,
                reason,
            });
        }
        (report, failed)
    }
}

pub(crate) struct DeclarativeGuard {
    pub rules: Arc<Rules>,
    pub gate: Arc<PluginGate>,
}

impl ToolGuard for DeclarativeGuard {
    fn decide(&self, input: &GuardInput<'_>) -> Result<ToolDecision, String> {
        Ok(self
            .verdict(input)?
            .map_or(ToolDecision::Allow, |verdict| verdict.decision))
    }

    fn verdict(&self, input: &GuardInput<'_>) -> Result<Option<Verdict>, String> {
        if !self.gate.enabled().map_err(|err| err.to_string())? {
            return Ok(None);
        }
        let (report, failed) = self.rules.evaluate(None, Some(input.tool), input.args);
        if !report.matches.is_empty() {
            self.gate.record(!failed);
        }
        Ok(report
            .matches
            .into_iter()
            .find(|rule| rule.decision == report.decision)
            .map(|rule| Verdict {
                decision: rule.decision,
                reason: rule.reason,
            }))
    }
}
