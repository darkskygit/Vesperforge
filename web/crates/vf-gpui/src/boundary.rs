use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Health classification shown by the Ring 0 bar lights and plugin popover.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PluginHealthState {
    Healthy,
    Degraded,
    BreakerOpen,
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
}

impl PluginHealthRecord {
    /// Returns the first 7 hex characters of `content_hash` for compact UI display.
    pub fn short_hash(&self) -> &str {
        let len = self.content_hash.len().min(7);
        self.content_hash.get(..len).unwrap_or(&self.content_hash)
    }
}

/// Aggregated counts displayed in the 28 px Ring 0 bar.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HealthSummary {
    pub healthy: usize,
    pub degraded: usize,
    pub breaker_open: usize,
}

/// Host error boundary and 3-strike circuit breaker registry.
#[derive(Clone, Debug)]
pub struct SlotBoundaryRegistry {
    records: BTreeMap<PluginHashKey, PluginHealthRecord>,
    max_strikes: u8,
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
        }
    }

    pub fn register_plugin(&mut self, plugin_id: impl Into<String>, content_hash: impl Into<String>) {
        let plugin_id = plugin_id.into();
        let content_hash = content_hash.into();
        let key = PluginHashKey {
            plugin_id: plugin_id.clone(),
            content_hash: content_hash.clone(),
        };
        // A new content hash closes any previous breaker for the same plugin_id.
        self.records
            .retain(|k, _| k.plugin_id != plugin_id || k.content_hash == content_hash);
        self.records.entry(key).or_insert(PluginHealthRecord {
            plugin_id,
            content_hash,
            state: PluginHealthState::Healthy,
            strikes: 0,
            fallback_slots: 0,
            disabled: false,
            last_diagnostic: None,
        });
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
            rec.state = PluginHealthState::Healthy;
            rec.last_diagnostic = None;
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

    pub fn summary(&self) -> HealthSummary {
        let mut out = HealthSummary::default();
        for rec in self.records.values() {
            if rec.disabled {
                continue;
            }
            match rec.state {
                PluginHealthState::Healthy => out.healthy += 1,
                PluginHealthState::Degraded => out.degraded += 1,
                PluginHealthState::BreakerOpen => out.breaker_open += 1,
            }
        }
        out
    }

    pub fn records(&self) -> Vec<&PluginHealthRecord> {
        self.records.values().collect()
    }

    fn ensure_record(&mut self, plugin_id: &str, content_hash: &str) -> &mut PluginHealthRecord {
        let key = PluginHashKey {
            plugin_id: plugin_id.to_owned(),
            content_hash: content_hash.to_owned(),
        };
        self.records.entry(key).or_insert_with(|| PluginHealthRecord {
            plugin_id: plugin_id.to_owned(),
            content_hash: content_hash.to_owned(),
            state: PluginHealthState::Healthy,
            strikes: 0,
            fallback_slots: 0,
            disabled: false,
            last_diagnostic: None,
        })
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

        assert_eq!(reg.record_failure("lint-panel", "c21f7b0abcdef", diag.clone()), PluginHealthState::Degraded);
        assert!(!reg.is_blocked("lint-panel", "c21f7b0abcdef"));
        assert_eq!(reg.record_failure("lint-panel", "c21f7b0abcdef", diag.clone()), PluginHealthState::Degraded);
        assert!(!reg.is_blocked("lint-panel", "c21f7b0abcdef"));
        assert_eq!(reg.record_failure("lint-panel", "c21f7b0abcdef", diag), PluginHealthState::BreakerOpen);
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
        assert_eq!(reg.record_failure("p1", "111", diag.clone()), PluginHealthState::Degraded);
        assert_eq!(reg.record_failure("p1", "111", diag.clone()), PluginHealthState::Degraded);
        assert_eq!(reg.record_failure("p1", "111", diag), PluginHealthState::BreakerOpen);
    }
}
