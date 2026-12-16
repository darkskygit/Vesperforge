use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use vf_harness_proto::events::ServiceHealthView;

/// Health classification shown by the host menu and its button.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PluginHealthState {
    Healthy,
    Degraded,
    RolledBack,
    NeedsTrust,
    BreakerOpen,
}

/// Outcome of a single stage during 4-stage `plugin_reload`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReloadStageStatus {
    Passed,
    Failed,
    NotReached,
}

/// Step-level result inside a 4-stage `plugin_reload` failure report.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReloadStageStep {
    pub name: String,
    pub status: ReloadStageStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pointer: Option<String>,
}

/// Details of a failed `plugin_reload` where the host retained the last known good snapshot.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReloadReport {
    pub target_hash: String,
    pub failed_stage_index: u8,
    pub failed_stage_name: String,
    #[serde(default)]
    pub agent_initiated: bool,
    #[serde(default)]
    pub steps: Vec<ReloadStageStep>,
}

/// Structured diagnostic captured when a slot falls back or a token override clamps.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotDiagnostic {
    pub stage: String,
    pub code: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pointer: Option<String>,
}

/// Stable circuit-breaker key scoped by `(plugin_id, content_hash)`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PluginHashKey {
    pub plugin_id: String,
    pub content_hash: String,
}

/// Per-plugin health record tracked by the host error boundary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginHealthRecord {
    pub plugin_id: String,
    pub content_hash: String,
    pub state: PluginHealthState,
    pub strikes: u8,
    pub fallback_slots: u32,
    pub disabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_diagnostic: Option<SlotDiagnostic>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plugin_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strike_span_s: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reload_report: Option<ReloadReport>,
    #[serde(default)]
    pub needs_trust: bool,
    #[serde(default)]
    pub more_instances: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_health: Option<ServiceHealthView>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_failed_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_failed_ms: Option<u64>,
}

impl PluginHealthRecord {
    /// Returns the first 7 hex characters of `content_hash` for compact UI display.
    pub fn short_hash(&self) -> &str {
        let len = self.content_hash.len().min(7);
        self.content_hash.get(..len).unwrap_or(&self.content_hash)
    }
}

/// Counts of plugins in each health state.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HealthSummary {
    pub healthy: usize,
    pub degraded: usize,
    pub rolled_back: usize,
    pub needs_trust: usize,
    pub breaker_open: usize,
}

/// Per plugin tally of one render pass.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PassTally {
    pub evaluated: u32,
    pub failed: u32,
    pub diagnostic: Option<SlotDiagnostic>,
}

/// Host error boundary and 3-strike circuit breaker registry.
#[derive(Clone, Debug)]
pub struct SlotBoundaryRegistry {
    records: BTreeMap<PluginHashKey, PluginHealthRecord>,
    max_strikes: u8,
    pass: Option<BTreeMap<PluginHashKey, PassTally>>,
}

impl Default for SlotBoundaryRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl SlotBoundaryRegistry {
    pub fn new() -> Self {
        Self {
            records: BTreeMap::new(),
            max_strikes: 3,
            pass: None,
        }
    }

    /// Opens a render pass. Failures noted before `end_pass` count as one strike per plugin hash.
    pub fn begin_pass(&mut self) {
        self.pass = Some(BTreeMap::new());
    }

    pub fn pass_open(&self) -> bool {
        self.pass.is_some()
    }

    /// Notes that one instance of the plugin was evaluated in the open pass.
    pub fn note_evaluated(&mut self, plugin_id: &str, content_hash: &str) {
        if let Some(pass) = self.pass.as_mut() {
            let tally = pass.entry(hash_key(plugin_id, content_hash)).or_default();
            tally.evaluated = tally.evaluated.saturating_add(1);
        }
    }

    /// Notes a failed instance. Without an open pass the failure is its own pass.
    pub fn note_failure(
        &mut self,
        plugin_id: &str,
        content_hash: &str,
        diagnostic: SlotDiagnostic,
    ) {
        if let Some(pass) = self.pass.as_mut() {
            let tally = pass.entry(hash_key(plugin_id, content_hash)).or_default();
            tally.evaluated = tally.evaluated.max(tally.failed.saturating_add(1));
            tally.failed = tally.failed.saturating_add(1);
            if tally.diagnostic.is_none() {
                tally.diagnostic = Some(diagnostic);
            }
            return;
        }
        self.record_failure(plugin_id, content_hash, diagnostic);
    }

    /// Tally of the open pass for one plugin hash.
    pub fn pass_tally(&self, plugin_id: &str, content_hash: &str) -> Option<&PassTally> {
        self.pass
            .as_ref()
            .and_then(|pass| pass.get(&hash_key(plugin_id, content_hash)))
    }

    /// Closes the pass. A failed plugin gains one strike. A plugin that evaluated at least one
    /// instance with no failure and is not isolated returns to zero strikes. A plugin that was not
    /// evaluated keeps its count.
    pub fn end_pass(&mut self, now_ms: u64) {
        let Some(pass) = self.pass.take() else {
            return;
        };
        for (key, tally) in pass {
            if tally.failed > 0 {
                let diag = tally.diagnostic.unwrap_or(SlotDiagnostic {
                    stage: "render".to_owned(),
                    code: "render_failed".to_owned(),
                    message: "render failed".to_owned(),
                    pointer: None,
                });
                self.record_failure(&key.plugin_id, &key.content_hash, diag);
                self.stamp_failure_time(&key.plugin_id, &key.content_hash, now_ms);
                if let Some(rec) = self.records.get_mut(&key) {
                    rec.more_instances = tally.failed.saturating_sub(1);
                }
                continue;
            }
            if tally.evaluated == 0 {
                continue;
            }
            if let Some(rec) = self.records.get_mut(&key)
                && rec.state != PluginHealthState::BreakerOpen
                && !matches!(rec.service_health, Some(ServiceHealthView::Restarting { .. }))
                && (rec.strikes > 0 || rec.state == PluginHealthState::Degraded)
            {
                rec.strikes = 0;
                rec.fallback_slots = 0;
                rec.more_instances = 0;
                rec.last_diagnostic = None;
                rec.strike_span_s = None;
                rec.first_failed_ms = None;
                rec.last_failed_ms = None;
                rec.state = settled_state(rec);
            }
        }
    }

    /// Stamps the failure clock on the record for the strip details line.
    fn stamp_failure_time(&mut self, plugin_id: &str, content_hash: &str, now_ms: u64) {
        if let Some(rec) = self.records.get_mut(&hash_key(plugin_id, content_hash))
            && rec.strikes > 0
        {
            if rec.first_failed_ms.is_none() {
                rec.first_failed_ms = Some(now_ms);
            }
            rec.last_failed_ms = Some(now_ms);
            if let Some(first) = rec.first_failed_ms {
                rec.strike_span_s = Some((now_ms.saturating_sub(first) / 1000) as u32);
            }
        }
    }

    pub fn record(&self, plugin_id: &str, content_hash: &str) -> Option<&PluginHealthRecord> {
        self.records.get(&hash_key(plugin_id, content_hash))
    }

    pub fn register_plugin(
        &mut self,
        plugin_id: impl Into<String>,
        content_hash: impl Into<String>,
    ) {
        self.register_plugin_with_path(plugin_id, content_hash, None);
    }

    pub fn register_plugin_with_path(
        &mut self,
        plugin_id: impl Into<String>,
        content_hash: impl Into<String>,
        plugin_path: Option<String>,
    ) {
        let plugin_id = plugin_id.into();
        let content_hash = content_hash.into();
        let key = PluginHashKey {
            plugin_id: plugin_id.clone(),
            content_hash: content_hash.clone(),
        };
        // A new content hash closes any previous breaker for the same plugin_id.
        self.records
            .retain(|k, _| k.plugin_id != plugin_id || k.content_hash == content_hash);
        let rec = self.records.entry(key).or_insert(PluginHealthRecord {
            plugin_id,
            content_hash,
            state: PluginHealthState::Healthy,
            strikes: 0,
            fallback_slots: 0,
            disabled: false,
            last_diagnostic: None,
            plugin_path: None,
            strike_span_s: None,
            reload_report: None,
            needs_trust: false,
            more_instances: 0,
            service_health: None,
            first_failed_ms: None,
            last_failed_ms: None,
        });
        if plugin_path.is_some() {
            rec.plugin_path = plugin_path;
        }
    }

    pub fn service_health(&mut self, plugin_id: &str, health: ServiceHealthView) {
        for rec in self.records.values_mut().filter(|rec| rec.plugin_id == plugin_id) {
            let (state, strikes) = match &health {
                ServiceHealthView::Restarting { crash_count, .. } => (PluginHealthState::Degraded, *crash_count as u8),
                ServiceHealthView::Quarantined { crash_count, .. } => (PluginHealthState::BreakerOpen, *crash_count as u8),
                _ if rec.needs_trust => (PluginHealthState::NeedsTrust, 0),
                _ if rec.reload_report.is_some() => (PluginHealthState::RolledBack, 0),
                _ if rec.last_diagnostic.is_some() => (PluginHealthState::Degraded, rec.strikes),
                _ => (PluginHealthState::Healthy, 0),
            };
            rec.state = state;
            rec.strikes = strikes;
            rec.service_health = Some(health.clone());
        }
    }

    pub fn set_needs_trust(&mut self, plugin_id: &str, content_hash: &str, needs_trust: bool) {
        let rec = self.ensure_record(plugin_id, content_hash);
        rec.needs_trust = needs_trust;
        if needs_trust {
            if rec.state != PluginHealthState::BreakerOpen {
                rec.state = PluginHealthState::NeedsTrust;
            }
        } else if rec.state == PluginHealthState::NeedsTrust {
            rec.state = if rec.reload_report.is_some() {
                PluginHealthState::RolledBack
            } else if rec.fallback_slots > 0 || rec.last_diagnostic.is_some() {
                PluginHealthState::Degraded
            } else {
                PluginHealthState::Healthy
            };
        }
    }

    pub fn record_reload_failure(
        &mut self,
        plugin_id: &str,
        good_hash: &str,
        report: ReloadReport,
    ) {
        let rec = self.ensure_record(plugin_id, good_hash);
        rec.reload_report = Some(report);
        if !matches!(
            rec.state,
            PluginHealthState::BreakerOpen | PluginHealthState::NeedsTrust
        ) {
            rec.state = PluginHealthState::RolledBack;
        }
    }

    pub fn clear_reload_failure(&mut self, plugin_id: &str, _content_hash: &str) {
        for rec in self.records.values_mut() {
            if rec.plugin_id == plugin_id && rec.reload_report.is_some() {
                rec.reload_report = None;
                if rec.state == PluginHealthState::RolledBack {
                    rec.state = if rec.needs_trust {
                        PluginHealthState::NeedsTrust
                    } else if rec.fallback_slots > 0 || rec.last_diagnostic.is_some() {
                        PluginHealthState::Degraded
                    } else {
                        PluginHealthState::Healthy
                    };
                }
            }
        }
    }

    pub fn record_degraded(
        &mut self,
        plugin_id: &str,
        content_hash: &str,
        diagnostic: SlotDiagnostic,
    ) {
        let rec = self.ensure_record(plugin_id, content_hash);
        if rec.state == PluginHealthState::Healthy {
            rec.state = PluginHealthState::Degraded;
        }
        rec.last_diagnostic = Some(diagnostic);
    }

    /// Records a slot failure and opens the breaker on the third strike.
    pub fn record_failure(
        &mut self,
        plugin_id: &str,
        content_hash: &str,
        diagnostic: SlotDiagnostic,
    ) -> PluginHealthState {
        let max_strikes = self.max_strikes;
        let rec = self.ensure_record(plugin_id, content_hash);
        rec.strikes = rec.strikes.saturating_add(1);
        rec.fallback_slots = rec.fallback_slots.saturating_add(1);
        rec.last_diagnostic = Some(diagnostic);
        if rec.strikes >= max_strikes {
            rec.state = PluginHealthState::BreakerOpen;
        } else if rec.state == PluginHealthState::Healthy {
            rec.state = PluginHealthState::Degraded;
        }
        rec.state
    }

    /// Restores the breaker reported for an installed plugin.
    pub fn report_breaker(&mut self, plugin_id: &str, hash: &str, strikes: u8, quarantined: bool) {
        let max_strikes = self.max_strikes;
        let record = self.ensure_record(plugin_id, hash);
        record.strikes = if quarantined { max_strikes } else { strikes };
        if quarantined {
            record.state = PluginHealthState::BreakerOpen;
        } else if strikes > 0 && record.state == PluginHealthState::Healthy {
            record.state = PluginHealthState::Degraded;
        }
    }

    pub fn is_blocked(&self, plugin_id: &str, content_hash: &str) -> bool {
        let key = PluginHashKey {
            plugin_id: plugin_id.to_owned(),
            content_hash: content_hash.to_owned(),
        };
        self.records
            .get(&key)
            .is_some_and(|r| r.disabled || r.state == PluginHealthState::BreakerOpen)
    }

    /// Explicitly retries a tripped plugin entry by clearing its strike counter.
    pub fn retry(&mut self, plugin_id: &str, content_hash: &str) -> bool {
        let key = PluginHashKey {
            plugin_id: plugin_id.to_owned(),
            content_hash: content_hash.to_owned(),
        };
        if let Some(rec) = self.records.get_mut(&key) {
            rec.strikes = 0;
            rec.fallback_slots = 0;
            rec.disabled = false;
            rec.strike_span_s = None;
            rec.last_diagnostic = None;
            rec.more_instances = 0;
            rec.first_failed_ms = None;
            rec.last_failed_ms = None;
            rec.state = settled_state(rec);
            return true;
        }
        false
    }

    pub fn set_disabled(&mut self, plugin_id: &str, disabled: bool) {
        for rec in self.records.values_mut() {
            if rec.plugin_id == plugin_id {
                rec.disabled = disabled;
            }
        }
    }

    pub fn remove_plugin(&mut self, plugin_id: &str) {
        self.records.retain(|k, _| k.plugin_id != plugin_id);
    }

    pub fn summary(&self) -> HealthSummary {
        let mut out = HealthSummary::default();
        for rec in self.records.values() {
            if rec.disabled {
                continue;
            }
            match rec.state {
                PluginHealthState::Healthy => out.healthy += 1,
                PluginHealthState::Degraded => out.degraded += 1,
                PluginHealthState::RolledBack => out.rolled_back += 1,
                PluginHealthState::NeedsTrust => out.needs_trust += 1,
                PluginHealthState::BreakerOpen => out.breaker_open += 1,
            }
        }
        out
    }

    pub fn highest_state(&self) -> Option<PluginHealthState> {
        self.records
            .values()
            .filter(|r| !r.disabled)
            .map(|r| r.state)
            .max()
    }

    pub fn records(&self) -> Vec<&PluginHealthRecord> {
        self.records.values().collect()
    }

    fn ensure_record(&mut self, plugin_id: &str, content_hash: &str) -> &mut PluginHealthRecord {
        let key = PluginHashKey {
            plugin_id: plugin_id.to_owned(),
            content_hash: content_hash.to_owned(),
        };
        self.records
            .entry(key)
            .or_insert_with(|| PluginHealthRecord {
                plugin_id: plugin_id.to_owned(),
                content_hash: content_hash.to_owned(),
                state: PluginHealthState::Healthy,
                strikes: 0,
                fallback_slots: 0,
                disabled: false,
                last_diagnostic: None,
                plugin_path: None,
                strike_span_s: None,
                reload_report: None,
                needs_trust: false,
                more_instances: 0,
                service_health: None,
                first_failed_ms: None,
                last_failed_ms: None,
            })
    }
}

fn hash_key(plugin_id: &str, content_hash: &str) -> PluginHashKey {
    PluginHashKey {
        plugin_id: plugin_id.to_owned(),
        content_hash: content_hash.to_owned(),
    }
}

fn settled_state(rec: &PluginHealthRecord) -> PluginHealthState {
    if rec.needs_trust {
        PluginHealthState::NeedsTrust
    } else if rec.reload_report.is_some() {
        PluginHealthState::RolledBack
    } else {
        PluginHealthState::Healthy
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circuit_breaker_opens_on_third_failure_and_resets_on_new_hash() {
        let mut reg = SlotBoundaryRegistry::new();
        reg.register_plugin("lint-panel", "c21f7b0abcdef");
        let diag = SlotDiagnostic {
            stage: "eval".to_owned(),
            code: "unknown_field".to_owned(),
            message: "missing field".to_owned(),
            pointer: Some("/rows/field".to_owned()),
        };

        assert_eq!(
            reg.record_failure("lint-panel", "c21f7b0abcdef", diag.clone()),
            PluginHealthState::Degraded
        );
        assert!(!reg.is_blocked("lint-panel", "c21f7b0abcdef"));
        assert_eq!(
            reg.record_failure("lint-panel", "c21f7b0abcdef", diag.clone()),
            PluginHealthState::Degraded
        );
        assert!(!reg.is_blocked("lint-panel", "c21f7b0abcdef"));
        assert_eq!(
            reg.record_failure("lint-panel", "c21f7b0abcdef", diag),
            PluginHealthState::BreakerOpen
        );
        assert!(reg.is_blocked("lint-panel", "c21f7b0abcdef"));
        assert_eq!(reg.summary().breaker_open, 1);

        reg.register_plugin("lint-panel", "d999999abcdef");
        assert!(!reg.is_blocked("lint-panel", "d999999abcdef"));
        assert_eq!(reg.summary().healthy, 1);
        assert_eq!(reg.summary().breaker_open, 0);
    }

    #[test]
    fn default_registry_uses_three_strike_threshold() {
        let mut reg = SlotBoundaryRegistry::default();
        let diag = SlotDiagnostic {
            stage: "eval".to_owned(),
            code: "err".to_owned(),
            message: "fail".to_owned(),
            pointer: None,
        };
        assert_eq!(
            reg.record_failure("p1", "111", diag.clone()),
            PluginHealthState::Degraded
        );
        assert_eq!(
            reg.record_failure("p1", "111", diag.clone()),
            PluginHealthState::Degraded
        );
        assert_eq!(
            reg.record_failure("p1", "111", diag),
            PluginHealthState::BreakerOpen
        );
    }

    #[test]
    fn pass_counts_one_strike_per_failed_pass_and_resets_only_on_a_clean_evaluated_pass() {
        let diag = SlotDiagnostic {
            stage: "eval".to_owned(),
            code: "eval_limit".to_owned(),
            message: "max_ops exceeded".to_owned(),
            pointer: Some("/root/children/2".to_owned()),
        };
        let mut reg = SlotBoundaryRegistry::new();
        reg.register_plugin("repo.check", "3f9a");

        reg.begin_pass();
        for _ in 0..5 {
            reg.note_failure("repo.check", "3f9a", diag.clone());
        }
        reg.end_pass(0);
        let rec = reg.record("repo.check", "3f9a").cloned();
        assert_eq!(rec.as_ref().map(|r| r.strikes), Some(1));
        assert_eq!(rec.as_ref().map(|r| r.more_instances), Some(4));

        reg.begin_pass();
        reg.end_pass(0);
        assert_eq!(reg.record("repo.check", "3f9a").map(|r| r.strikes), Some(1));

        reg.begin_pass();
        reg.note_failure("repo.check", "3f9a", diag.clone());
        reg.end_pass(0);
        assert_eq!(reg.record("repo.check", "3f9a").map(|r| r.strikes), Some(2));

        reg.begin_pass();
        reg.note_evaluated("repo.check", "3f9a");
        reg.end_pass(0);
        let rec = reg.record("repo.check", "3f9a").cloned();
        assert_eq!(rec.as_ref().map(|r| r.strikes), Some(0));
        assert_eq!(rec.map(|r| r.state), Some(PluginHealthState::Healthy));

        for _ in 0..3 {
            reg.begin_pass();
            reg.note_evaluated("repo.check", "3f9a");
            reg.note_failure("repo.check", "3f9a", diag.clone());
            reg.end_pass(0);
        }
        assert!(reg.is_blocked("repo.check", "3f9a"));

        reg.begin_pass();
        reg.note_evaluated("repo.check", "3f9a");
        reg.end_pass(0);
        assert!(reg.is_blocked("repo.check", "3f9a"));
        assert_eq!(reg.record("repo.check", "3f9a").map(|r| r.strikes), Some(3));
    }

    #[test]
    fn remove_plugin_clears_records_and_summary() {
        let mut reg = SlotBoundaryRegistry::new();
        reg.register_plugin("p1", "111");
        reg.set_needs_trust("p1", "111", true);
        assert_eq!(reg.summary().needs_trust, 1);

        reg.remove_plugin("p1");
        assert!(reg.records().is_empty());
        assert_eq!(reg.summary(), HealthSummary::default());
    }
}
