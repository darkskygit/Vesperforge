//! Isolate consecutive failures to a plugin and its exact content hash.

use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};

use serde::Serialize;

const STRIKES: u8 = 3;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Health {
    Healthy { consecutive_failures: u8 },
    Quarantined,
}

#[derive(Default)]
pub struct CircuitBreaker {
    failures: Mutex<HashMap<(String, String), u8>>,
}

impl CircuitBreaker {
    pub fn health(&self, plugin_id: &str, content_hash: &str) -> Health {
        let failures = self.failures.lock().unwrap_or_else(PoisonError::into_inner);
        let strikes = failures
            .get(&Self::key(plugin_id, content_hash))
            .copied()
            .unwrap_or_default();
        if strikes >= STRIKES {
            Health::Quarantined
        } else {
            Health::Healthy {
                consecutive_failures: strikes,
            }
        }
    }

    pub fn record_failure(&self, plugin_id: &str, content_hash: &str) {
        let mut failures = self.failures.lock().unwrap_or_else(PoisonError::into_inner);
        let strikes = failures
            .entry(Self::key(plugin_id, content_hash))
            .or_default();
        *strikes = (*strikes + 1).min(STRIKES);
    }

    pub fn record_success(&self, plugin_id: &str, content_hash: &str) {
        let mut failures = self.failures.lock().unwrap_or_else(PoisonError::into_inner);
        let key = Self::key(plugin_id, content_hash);
        if failures.get(&key).is_some_and(|&strikes| strikes < STRIKES) {
            failures.remove(&key);
        }
    }

    pub fn quarantine(&self, plugin_id: &str, content_hash: &str) {
        self.failures.lock().unwrap_or_else(PoisonError::into_inner)
            .insert(Self::key(plugin_id, content_hash), STRIKES);
    }

    pub fn reset(&self, plugin_id: &str, content_hash: &str) {
        self.failures
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&Self::key(plugin_id, content_hash));
    }

    fn key(plugin_id: &str, content_hash: &str) -> (String, String) {
        (plugin_id.to_owned(), content_hash.to_owned())
    }
}
