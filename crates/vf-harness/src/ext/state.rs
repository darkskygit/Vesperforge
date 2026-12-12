//! Plugin state carried across one request and its response.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Maximum compact JSON size of either visible state map.
pub const MAX_SCOPE_BYTES: usize = 32 * 1024;
const MAX_KEY_BYTES: usize = 128;

/// A key belongs to one state map and is always treated literally.
pub fn valid_key(key: &str) -> bool {
    !key.is_empty() && key.len() <= MAX_KEY_BYTES && !key.chars().any(char::is_control)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StateScope {
    Branch,
    Session,
}

/// The calling plugin's state at the moment the host built the request.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct StateSnapshot {
    pub branch: BTreeMap<String, Value>,
    pub session: BTreeMap<String, Value>,
}

impl StateSnapshot {
    pub(crate) fn scope(&self, scope: StateScope) -> &BTreeMap<String, Value> {
        match scope {
            StateScope::Branch => &self.branch,
            StateScope::Session => &self.session,
        }
    }

    pub(crate) fn scope_mut(&mut self, scope: StateScope) -> &mut BTreeMap<String, Value> {
        match scope {
            StateScope::Branch => &mut self.branch,
            StateScope::Session => &mut self.session,
        }
    }
}

/// A set stores any JSON value, including null. A delete removes the key.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum StateMutation {
    Set {
        scope: StateScope,
        key: String,
        value: Value,
    },
    Delete {
        scope: StateScope,
        key: String,
    },
}

impl StateMutation {
    pub(crate) fn target(&self) -> (StateScope, &str) {
        match self {
            Self::Set { scope, key, .. } | Self::Delete { scope, key } => (*scope, key),
        }
    }
}

/// Changes proposed by one plugin response. The host supplies all ownership and node identifiers.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(try_from = "Vec<StateMutation>")]
pub struct StatePatch(Vec<StateMutation>);

impl StatePatch {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(crate) fn mutations(&self) -> &[StateMutation] {
        &self.0
    }
}

impl TryFrom<Vec<StateMutation>> for StatePatch {
    type Error = &'static str;

    fn try_from(mutations: Vec<StateMutation>) -> Result<Self, Self::Error> {
        let mut targets = BTreeSet::new();
        let mut branch = BTreeMap::new();
        let mut session = BTreeMap::new();
        for mutation in &mutations {
            let (scope, key) = mutation.target();
            if !valid_key(key) {
                return Err("invalid plugin state key");
            }
            if !targets.insert((scope, key)) {
                return Err("duplicate plugin state key in patch");
            }
            if let StateMutation::Set { value, .. } = mutation {
                match scope {
                    StateScope::Branch => branch.insert(key, value),
                    StateScope::Session => session.insert(key, value),
                };
            }
        }
        if !scope_fits(&branch) || !scope_fits(&session) {
            return Err("plugin state patch exceeds the scope limit");
        }
        Ok(Self(mutations))
    }
}

pub(crate) fn scope_fits(values: &impl Serialize) -> bool {
    serde_json::to_vec(values).is_ok_and(|json| json.len() <= MAX_SCOPE_BYTES)
}
