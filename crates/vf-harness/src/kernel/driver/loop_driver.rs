//! Run-local driver selection and the shared budget for its run tree.

use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex, OnceLock};

use crate::ext::loop_driver::{CoreReactDriver, Directive, DriverInput, DriverPhase, LoopDriver};
use crate::kernel::{KernelError, SessionKernel, lock};

const SUBTASKS: usize = 32;
const MAX_SUBTASK_DEPTH: u8 = 4;

#[derive(Clone, Copy, Default)]
struct LoopBudget {
    max_model_calls: Option<usize>,
    max_tool_calls: Option<usize>,
}

static PROCESS_BUDGET: OnceLock<LoopBudget> = OnceLock::new();

impl SessionKernel {
    /// Sets the binary's default limits before it starts any sessions. An unset limit is unbounded.
    pub fn configure_process_loop_budget(
        max_model_calls: Option<usize>,
        max_tool_calls: Option<usize>,
    ) -> Result<(), &'static str> {
        PROCESS_BUDGET
            .set(LoopBudget {
                max_model_calls,
                max_tool_calls,
            })
            .map_err(|_| "run budget already configured")
    }
}

pub(super) const MODEL_LIMIT: &str = "model call budget exhausted";
pub(super) const TOOL_LIMIT: &str = "tool call budget exhausted";

#[derive(Debug)]
pub(super) enum CheckedDirective {
    CallModel,
    RunTools,
    Park,
    AwaitUser { question: String },
    SpawnSubtask { prompt: String },
    Finish,
}

struct Remaining {
    model_calls: Option<usize>,
    tool_calls: Option<usize>,
    subtasks: usize,
}

pub(super) struct RunBudget {
    remaining: Arc<Mutex<Remaining>>,
    depth: u8,
}

impl RunBudget {
    pub(super) fn root(model_limit: Option<NonZeroUsize>) -> Self {
        let mut limits = PROCESS_BUDGET.get().copied().unwrap_or_default();
        if let Some(limit) = model_limit {
            limits.max_model_calls = Some(limit.get());
        }
        Self::new(limits)
    }

    fn new(limits: LoopBudget) -> Self {
        Self {
            remaining: Arc::new(Mutex::new(Remaining {
                model_calls: limits.max_model_calls,
                tool_calls: limits.max_tool_calls,
                subtasks: SUBTASKS,
            })),
            depth: 0,
        }
    }

    fn input(&self, phase: DriverPhase, pending_tools: usize) -> DriverInput {
        let remaining = lock(&self.remaining);
        DriverInput {
            phase,
            pending_tools,
            model_calls_left: remaining.model_calls.unwrap_or(usize::MAX),
            tool_calls_left: remaining.tool_calls.unwrap_or(usize::MAX),
            subtasks_left: remaining.subtasks,
            depth: self.depth,
        }
    }

    fn charge(
        &self,
        directive: &CheckedDirective,
        pending_tools: usize,
    ) -> Result<Option<&'static str>, KernelError> {
        let mut remaining = lock(&self.remaining);
        let exhausted = match directive {
            CheckedDirective::CallModel => {
                (!reserve(&mut remaining.model_calls, 1)).then_some(MODEL_LIMIT)
            }
            CheckedDirective::RunTools => {
                (!reserve(&mut remaining.tool_calls, pending_tools)).then_some(TOOL_LIMIT)
            }
            CheckedDirective::SpawnSubtask { .. } => {
                let message = if self.depth >= MAX_SUBTASK_DEPTH {
                    Some("subtask depth limit reached")
                } else if let Some(left) = remaining.subtasks.checked_sub(1) {
                    remaining.subtasks = left;
                    None
                } else {
                    Some("subtask budget exhausted")
                };
                if let Some(message) = message {
                    return Err(KernelError::Rejected {
                        code: "driver_budget",
                        message,
                    });
                }
                None
            }
            CheckedDirective::Park
            | CheckedDirective::AwaitUser { .. }
            | CheckedDirective::Finish => None,
        };
        Ok(exhausted)
    }
}

fn reserve(remaining: &mut Option<usize>, amount: usize) -> bool {
    if let Some(current) = remaining {
        let Some(left) = current.checked_sub(amount) else {
            return false;
        };
        *current = left;
    }
    true
}

pub(super) struct Driver {
    core: Arc<dyn LoopDriver>,
    alternate: Option<Arc<dyn LoopDriver>>,
    budget: RunBudget,
}

impl Driver {
    pub(super) fn with_budget(
        core: Option<Arc<dyn LoopDriver>>,
        alternate: Option<Arc<dyn LoopDriver>>,
        budget: RunBudget,
    ) -> Self {
        Self {
            core: core.unwrap_or_else(|| Arc::new(CoreReactDriver)),
            alternate,
            budget,
        }
    }

    pub(super) fn disable_alternate(&mut self) {
        self.alternate = None;
    }

    pub(super) async fn decide(
        &mut self,
        phase: DriverPhase,
        pending_tools: usize,
    ) -> Result<CheckedDirective, KernelError> {
        let input = self.budget.input(phase, pending_tools);
        if let Some(alternate) = &self.alternate {
            if alternate.available()
                && let Ok(directive) = alternate.decide(&input).await
                && alternate.available()
                && let Ok(checked) = check(directive, &input)
            {
                return Ok(checked);
            }
            self.disable_alternate();
        }
        let directive = self
            .core
            .decide(&input)
            .await
            .map_err(KernelError::Invalid)?;
        check(directive, &input)
    }

    /// Recheck the latest uncharged decision from `decide` after a refresh in the same phase.
    /// At this point a pinned alternate exists only if it supplied the decision.
    pub(super) async fn revalidate_decision(
        &mut self,
        phase: DriverPhase,
        pending_tools: usize,
        original: CheckedDirective,
    ) -> Result<CheckedDirective, KernelError> {
        if self
            .alternate
            .as_ref()
            .is_some_and(|alternate| !alternate.available())
        {
            self.disable_alternate();
            return self.decide(phase, pending_tools).await;
        }
        Ok(original)
    }

    pub(super) fn check(
        &self,
        phase: DriverPhase,
        pending_tools: usize,
        directive: Directive,
    ) -> Result<CheckedDirective, KernelError> {
        check(directive, &self.budget.input(phase, pending_tools))
    }

    pub(super) fn charge(
        &mut self,
        directive: &CheckedDirective,
        pending_tools: usize,
    ) -> Result<Option<&'static str>, KernelError> {
        self.budget.charge(directive, pending_tools)
    }

    /// Use after charging the spawn. The child spends the same counters as its parent.
    pub(super) fn child_budget(&self) -> RunBudget {
        RunBudget {
            remaining: self.budget.remaining.clone(),
            depth: self.budget.depth + 1,
        }
    }
}

fn check(directive: Directive, input: &DriverInput) -> Result<CheckedDirective, KernelError> {
    directive
        .validate(input)
        .map_err(|message| KernelError::Rejected {
            code: "driver_directive",
            message,
        })?;
    Ok(match directive {
        Directive::CallModel {} => CheckedDirective::CallModel,
        Directive::RunTools {} => CheckedDirective::RunTools,
        Directive::Park {} => CheckedDirective::Park,
        Directive::AwaitUser { question } => CheckedDirective::AwaitUser { question },
        Directive::SpawnSubtask { prompt } => CheckedDirective::SpawnSubtask { prompt },
        Directive::Finish {} => CheckedDirective::Finish,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_and_tool_limits_are_optional_and_batches_charge_atomically() {
        let unbounded = RunBudget::new(LoopBudget::default());
        for _ in 0..300 {
            assert_eq!(
                unbounded.charge(&CheckedDirective::CallModel, 0).unwrap(),
                None
            );
            assert_eq!(
                unbounded.charge(&CheckedDirective::RunTools, 1).unwrap(),
                None
            );
        }

        let limited = RunBudget::new(LoopBudget {
            max_model_calls: Some(1),
            max_tool_calls: Some(2),
        });
        let child = RunBudget {
            depth: 1,
            remaining: limited.remaining.clone(),
        };
        assert_eq!(child.charge(&CheckedDirective::CallModel, 0).unwrap(), None);
        assert_eq!(
            limited.charge(&CheckedDirective::CallModel, 0).unwrap(),
            Some(MODEL_LIMIT)
        );
        assert_eq!(
            child.charge(&CheckedDirective::RunTools, 3).unwrap(),
            Some(TOOL_LIMIT)
        );
        assert_eq!(
            limited.charge(&CheckedDirective::RunTools, 2).unwrap(),
            None
        );
        assert_eq!(
            child.charge(&CheckedDirective::RunTools, 1).unwrap(),
            Some(TOOL_LIMIT)
        );
    }
}
