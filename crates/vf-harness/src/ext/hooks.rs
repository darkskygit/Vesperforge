//! Lifecycle providers return data for the kernel to validate and commit at a boundary.

use std::fmt;
use std::sync::Arc;

use serde_json::Value;

use super::state::{StatePatch, StateSnapshot};
use super::{BoxFuture, Origin};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HookPoint {
    OnInput,
    PreRequest,
    PrepareToolArgs,
    PostTool,
    Compact,
    OnYield,
    AfterTools,
    AfterRun,
    Park,
}

impl HookPoint {
    pub const ALL: [Self; 9] = [
        Self::OnInput,
        Self::PreRequest,
        Self::PrepareToolArgs,
        Self::PostTool,
        Self::Compact,
        Self::OnYield,
        Self::AfterTools,
        Self::AfterRun,
        Self::Park,
    ];

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|point| point.as_str() == name)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::OnInput => "on_input",
            Self::PreRequest => "pre_request",
            Self::PrepareToolArgs => "prepare_tool_args",
            Self::PostTool => "post_tool",
            Self::Compact => "compact",
            Self::OnYield => "on_yield",
            Self::AfterTools => "after_tools",
            Self::AfterRun => "after_run",
            Self::Park => "park",
        }
    }

    fn permits_state(self) -> bool {
        !matches!(self, Self::Compact | Self::AfterRun | Self::Park)
    }
}

#[derive(Debug, Eq, PartialEq)]
pub enum HookFailure {
    Inactive,
    Unavailable(String),
    Execution(String),
}

impl fmt::Display for HookFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Inactive => f.write_str("lifecycle provider is inactive"),
            Self::Unavailable(message) | Self::Execution(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for HookFailure {}

pub trait LifecycleHook: Send + Sync {
    fn point(&self) -> HookPoint;

    fn supports_state(&self) -> bool {
        false
    }

    fn call<'a>(
        &'a self,
        input: Value,
        state: Option<&'a StateSnapshot>,
    ) -> BoxFuture<'a, Result<Value, HookFailure>>;

    /// Records an execution outcome after the kernel has checked the effects.
    fn record(&self, _success: bool) {}
}

/// A provider and its host-owned identity from one pinned registry snapshot.
#[derive(Clone)]
pub struct HookBinding<'a> {
    pub(super) plugin_id: std::borrow::Cow<'a, str>,
    pub(super) origin: Origin,
    pub(super) provider: std::borrow::Cow<'a, Arc<dyn LifecycleHook>>,
}

impl HookBinding<'_> {
    pub fn plugin_id(&self) -> &str {
        &self.plugin_id
    }

    pub fn origin(&self) -> Origin {
        self.origin
    }

    /// Retains this provider's identity after the snapshot is released.
    pub fn provider(&self) -> Arc<dyn LifecycleHook> {
        Arc::clone(&self.provider)
    }

    pub(crate) fn into_owned(self) -> HookBinding<'static> {
        HookBinding {
            plugin_id: std::borrow::Cow::Owned(self.plugin_id.into_owned()),
            origin: self.origin,
            provider: std::borrow::Cow::Owned(self.provider.into_owned()),
        }
    }

    /// Compares the provider instance without comparing contribution metadata.
    pub fn matches_provider(&self, provider: &Arc<dyn LifecycleHook>) -> bool {
        Arc::ptr_eq(&self.provider, provider)
    }

    /// Checks whether a fresh snapshot still holds this exact provider.
    pub fn same_provider(&self, other: &HookBinding<'_>) -> bool {
        self.plugin_id == other.plugin_id
            && self.origin == other.origin
            && self.matches_provider(&other.provider)
    }

    pub fn supports_state(&self) -> bool {
        self.provider.point().permits_state() && self.provider.supports_state()
    }

    pub async fn invoke<T>(
        &self,
        input: Value,
        validate: impl FnOnce(Value) -> Result<T, String>,
    ) -> Result<T, HookFailure> {
        self.invoke_with_state(input, None, validate)
            .await
            .map(|(value, _)| value)
    }

    pub async fn invoke_with_state<T>(
        &self,
        input: Value,
        state: Option<&StateSnapshot>,
        validate: impl FnOnce(Value) -> Result<T, String>,
    ) -> Result<(T, StatePatch), HookFailure> {
        let state = state.filter(|_| self.supports_state());
        let outcome = self
            .provider
            .call(input, state)
            .await
            .and_then(|mut reply| {
                let fields = reply
                    .as_object_mut()
                    .ok_or_else(|| HookFailure::Execution("expected a hook reply object".into()))?;
                let patch = match fields.remove("state_patch") {
                    None => StatePatch::default(),
                    Some(value) if state.is_some() => serde_json::from_value(value)
                        .map_err(|err| HookFailure::Execution(err.to_string()))?,
                    Some(_) => {
                        return Err(HookFailure::Execution(
                            "hook does not have writable state".into(),
                        ));
                    }
                };
                validate(reply)
                    .map(|value| (value, patch))
                    .map_err(HookFailure::Execution)
            });
        match &outcome {
            Ok(_) => self.provider.record(true),
            Err(HookFailure::Execution(_)) => self.provider.record(false),
            _ => {}
        }
        outcome
    }
}
