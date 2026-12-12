//! Data-only loop decisions shared by built-in and external drivers.

use serde::{Deserialize, Serialize};

use super::BoxFuture;

/// The executor's current decision boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DriverPhase {
    Ready,
    ToolsPending,
    ModelComplete,
}

/// Facts the executor exposes to a driver for one decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct DriverInput {
    pub phase: DriverPhase,
    pub pending_tools: usize,
    pub model_calls_left: usize,
    pub tool_calls_left: usize,
    pub subtasks_left: usize,
    /// Zero for the root run.
    pub depth: u8,
}

/// An intent. The kernel checks it before making any changes.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Directive {
    CallModel {},
    /// Settle the entire committed tool batch with its original arguments.
    RunTools {},
    Park {},
    AwaitUser {
        question: String,
    },
    SpawnSubtask {
        prompt: String,
    },
    Finish {},
}

impl Directive {
    /// Check the transition and payload without consuming the run's budget.
    pub fn validate(&self, input: &DriverInput) -> Result<(), &'static str> {
        if input.phase == DriverPhase::ToolsPending {
            return match self {
                Self::RunTools {} if input.pending_tools > 0 => Ok(()),
                _ => Err("the driver must settle the pending tool batch"),
            };
        }
        if input.pending_tools != 0 {
            return Err("only the pending tools boundary can carry a tool batch");
        }
        match self {
            Self::RunTools {} => Err("there is no pending tool batch"),
            Self::Park {} if input.depth > 0 => Err("only the root driver may park"),
            Self::AwaitUser { question } => bounded_text(question, 4 * 1024),
            Self::SpawnSubtask { prompt } => bounded_text(prompt, 16 * 1024),
            Self::CallModel {} | Self::Park {} | Self::Finish {} => Ok(()),
        }
    }
}

fn bounded_text(text: &str, max_bytes: usize) -> Result<(), &'static str> {
    if text.len() > max_bytes || text.trim().is_empty() {
        return Err("driver text is empty or exceeds its byte limit");
    }
    Ok(())
}

/// A provider returns data to the kernel at a decision boundary.
pub trait LoopDriver: Send + Sync {
    /// Process drivers check the current authorization of the pinned binding.
    fn available(&self) -> bool {
        true
    }

    fn decide<'a>(&'a self, input: &'a DriverInput) -> BoxFuture<'a, Result<Directive, String>>;
}

/// The built-in model, tools, finish sequence.
pub struct CoreReactDriver;

impl LoopDriver for CoreReactDriver {
    fn decide<'a>(&'a self, input: &'a DriverInput) -> BoxFuture<'a, Result<Directive, String>> {
        Box::pin(async move {
            Ok(match input.phase {
                DriverPhase::Ready => Directive::CallModel {},
                DriverPhase::ToolsPending => Directive::RunTools {},
                DriverPhase::ModelComplete => Directive::Finish {},
            })
        })
    }
}
