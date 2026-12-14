//! Run-local driver selection and the shared budget for its run tree.

use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};

use crate::ext::loop_driver::{CoreReactDriver, Directive, DriverInput, DriverPhase, LoopDriver};
use crate::kernel::{KernelError, lock};

const MODEL_CALLS: usize = 64;
const TOOL_CALLS: usize = 256;
const SUBTASKS: usize = 32;
const MAX_SUBTASK_DEPTH: u8 = 4;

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
    model_calls: usize,
    tool_calls: usize,
    subtasks: usize,
}

pub(super) struct RunBudget {
    remaining: Arc<Mutex<Remaining>>,
    depth: u8,
}

impl RunBudget {
    fn root() -> Self {
        Self {
            remaining: Arc::new(Mutex::new(Remaining {
                model_calls: MODEL_CALLS,
                tool_calls: TOOL_CALLS,
                subtasks: SUBTASKS,
            })),
            depth: 0,
        }
    }

    /// A root budget whose run tree makes at most `model_calls` model calls.
    pub(super) fn with_model_calls(model_calls: NonZeroUsize) -> Self {
        let budget = Self::root();
        lock(&budget.remaining).model_calls = model_calls.get();
        budget
    }

    fn input(&self, phase: DriverPhase, pending_tools: usize) -> DriverInput {
        let remaining = lock(&self.remaining);
        DriverInput {
            phase,
            pending_tools,
            model_calls_left: remaining.model_calls,
            tool_calls_left: remaining.tool_calls,
            subtasks_left: remaining.subtasks,
            depth: self.depth,
        }
    }

    fn charge(
        &self,
        directive: &CheckedDirective,
        pending_tools: usize,
    ) -> Result<(), KernelError> {
        let mut remaining = lock(&self.remaining);
        match directive {
            CheckedDirective::CallModel => reserve(&mut remaining.model_calls, 1),
            CheckedDirective::RunTools => reserve(&mut remaining.tool_calls, pending_tools),
            CheckedDirective::SpawnSubtask { .. } if self.depth >= MAX_SUBTASK_DEPTH => {
                Err(KernelError::Rejected {
                    code: "driver_budget",
                    message: "subtask depth limit reached",
                })
            }
            CheckedDirective::SpawnSubtask { .. } => reserve(&mut remaining.subtasks, 1),
            CheckedDirective::Park
            | CheckedDirective::AwaitUser { .. }
            | CheckedDirective::Finish => Ok(()),
        }
    }
}

fn reserve(remaining: &mut usize, amount: usize) -> Result<(), KernelError> {
    *remaining = remaining.checked_sub(amount).ok_or(KernelError::Rejected {
        code: "driver_budget",
        message: "run budget exhausted",
    })?;
    Ok(())
}

pub(super) struct Driver {
    core: Arc<dyn LoopDriver>,
    alternate: Option<Arc<dyn LoopDriver>>,
    budget: RunBudget,
}

impl Driver {
    pub(super) fn new(
        core: Option<Arc<dyn LoopDriver>>,
        alternate: Option<Arc<dyn LoopDriver>>,
    ) -> Self {
        Self::with_budget(core, alternate, RunBudget::root())
    }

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
    ) -> Result<(), KernelError> {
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
