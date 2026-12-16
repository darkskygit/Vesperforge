//! Same-process exact/candidate probes for `tools/lossy_gate.py`.
//!
//! usage: vesperforge-lossy-gate --list-plans
//!    or: vesperforge-lossy-gate --model PATH --plan BITS [--widths N[,N]] [--glm-sparse-nax]
//!        [--mlx-cache-gib N] [--wired-gib N]
//!
//! Reads one JSON probe per stdin line and writes one JSON result per stdout line:
//! - `rollback`: Stage-0. Decode N steps with the candidate plan, roll back, decode again;
//!   tokens and device health must be bit-identical.
//! - `teacher`: Stage-1. Teacher-force `targets` and compare the exact and candidate readouts
//!   of every position on the device (full-vocabulary KL, top-128 + tail KL, flips, NLL).
//! - `fr256`: free-run the candidate for `steps` tokens from a savepoint, roll back, then
//!   teacher-force that trajectory with the exact plan: same-policy KL per step and the
//!   relative Frobenius distance of the recurrent states every `probe_every` steps.
//! - `width`: compare singleton decode with requested batch widths while rotating slot order.
//!   At least one requested width must be two or greater.
//! - `mtp`: compare greedy decode with and without the native draft head at each requested width.
//! - `needles`: one prefill of a haystack, then every question from one savepoint.

use std::{
    cell::{Cell, OnceCell},
    collections::BTreeMap,
    env,
    io::{self, BufRead, Write},
    path::PathBuf,
    process::ExitCode,
    time::Instant,
};

use serde::Deserialize;
use serde_json::{Value, json};
use vesperforge::{
    chat,
    dflash2::{self, DFlash2Manifest, DraftQuant, TargetArchSpec},
    load_policy,
    precision::{ModelKind, Plan, VfHealth},
    protocol::SamplingSpec,
    text::{DualStats, MTP_VERIFY_ROWS, SavepointId, TextModel, TextSession, dsv41_verify_nax_hits,
        nax_verify_qmv_calls_by_width as nax_verify_calls_by_width, nax_verify_sdpa_calls_by_width},
};

const DEEPSEEK_WIDE_ROWS: usize = Plan::DSV41_VERIFY_NAX_MIN_ROWS;
const DEEPSEEK_MAX_WIDE_ROWS: usize = 32;

#[derive(Deserialize)]
struct Question {
    ids: Vec<u32>,
    answer: Vec<u32>,
}

fn default_steps() -> usize {
    256
}

fn default_probe_every() -> usize {
    16
}

fn default_session_bench_tokens() -> usize {
    256
}

fn default_widths() -> Vec<usize> {
    vec![1, 2]
}

fn default_mtp_widths() -> Vec<usize> {
    vec![1, 2, 4]
}

fn default_mtp_steps() -> usize {
    64
}

fn validate_widths(widths: &[usize], max: usize) -> Result<()> {
    if widths.is_empty() || widths.iter().enumerate().any(|(i, width)| {
        !(1..=max).contains(width) || widths[..i].contains(width)
    }) {
        return Err(format!("probe widths must be unique integers from 1 to {max}").into());
    }
    Ok(())
}

fn probe_context(prompt: &[u32], steps: usize) -> Result<usize> {
    prompt.len().checked_add(steps).and_then(|n| n.checked_add(1))
        .ok_or_else(|| "probe context length exceeds the supported range".into())
}

fn first_divergence<T: PartialEq>(plain: &[T], actual: &[T]) -> Option<usize> {
    plain.iter().zip(actual).position(|(x, y)| x != y)
        .or_else(|| (plain.len() != actual.len()).then_some(plain.len().min(actual.len())))
}

#[derive(Deserialize)]
struct SessionQuestion {
    question_id: String,
    question: String,
}

#[derive(Deserialize)]
struct SessionBatchItem {
    question_id: String,
    prompt: String,
}

#[derive(Deserialize)]
struct SessionPrefixLane {
    prefix: String,
    questions: Vec<SessionQuestion>,
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Probe {
    Rollback { id: String, prompt_ids: Vec<u32>, #[serde(default = "default_steps")] steps: usize },
    Teacher { id: String, prompt_ids: Vec<u32>, targets: Vec<u32> },
    Fr256 {
        id: String,
        prompt_ids: Vec<u32>,
        #[serde(default = "default_steps")]
        steps: usize,
        #[serde(default = "default_probe_every")]
        probe_every: usize,
    },
    Width {
        id: String,
        prompt_ids: Vec<u32>,
        #[serde(default = "default_steps")]
        steps: usize,
        widths: Option<Vec<usize>>,
    },
    Mtp {
        id: String,
        prompt_ids: Vec<u32>,
        #[serde(default = "default_mtp_steps")]
        steps: usize,
        #[serde(default = "default_mtp_widths")]
        widths: Vec<usize>,
    },
    Needles { id: String, prompt_ids: Vec<u32>, questions: Vec<Question> },
    SessionPrefix {
        id: String,
        prefix: String,
        questions: Vec<SessionQuestion>,
        #[serde(default)]
        thinking: bool,
        #[serde(default = "default_session_bench_tokens")]
        max_tokens: usize,
    },
    SessionBatch {
        id: String,
        items: Vec<SessionBatchItem>,
        #[serde(default)]
        thinking: bool,
        #[serde(default = "default_session_bench_tokens")]
        max_tokens: usize,
    },
    SessionPrefixBatch {
        id: String,
        lanes: Vec<SessionPrefixLane>,
        #[serde(default)]
        thinking: bool,
        #[serde(default = "default_session_bench_tokens")]
        max_tokens: usize,
    },
    Encode {
        id: String,
        text: String,
        #[serde(default)]
        raw: bool,
        #[serde(default)]
        thinking: bool,
        /// Requested target transitions. DFlash2 rounds up to a full block.
        #[serde(default)]
        teacher_steps: usize,
    },
}

impl Probe {
    fn op_name(&self) -> &'static str {
        match self {
            Self::Rollback { .. } => "rollback",
            Self::Teacher { .. } => "teacher",
            Self::Fr256 { .. } => "fr256",
            Self::Width { .. } => "width",
            Self::Mtp { .. } => "mtp",
            Self::Needles { .. } => "needles",
            Self::SessionPrefix { .. } => "session_prefix",
            Self::SessionBatch { .. } => "session_batch",
            Self::SessionPrefixBatch { .. } => "session_prefix_batch",
            Self::Encode { .. } => "encode",
        }
    }
}

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn teacher_transitions(target_count: usize, draft_rows: Option<usize>) -> Result<usize> {
    let transitions = target_count.saturating_sub(1);
    if let Some(rows) = draft_rows {
        if transitions == 0 || !transitions.is_multiple_of(rows) {
            return Err(format!(
                "DFlash2 teacher needs a positive multiple of {rows} block rows, got {transitions} transitions"
            ).into());
        }
    } else if transitions == 0 {
        return Err("teacher needs at least two target tokens".into());
    }
    Ok(transitions)
}

fn encode_transitions(teacher_steps: usize, draft_rows: Option<usize>) -> Result<usize> {
    match draft_rows.filter(|&rows| rows > 0) {
        Some(rows) => teacher_steps.div_ceil(rows).checked_mul(rows)
            .ok_or_else(|| "teacher step count exceeds the supported range".into()),
        None => Ok(teacher_steps),
    }
}

#[derive(Default)]
struct ProbeTrace {
    seed: u32,
    tokens: Vec<u32>,
    readout_bits: Vec<[u32; 3]>,
}

impl ProbeTrace {
    fn divergence(&self, other: &Self) -> Option<usize> {
        if self.seed != other.seed {
            Some(0)
        } else {
            first_divergence(&self.tokens, &other.tokens)
        }
    }

    fn push_decode(&mut self, token: u32, health: VfHealth) -> Result<()> {
        if !health.is_finite() {
            return Err("width probe saw non-finite logits".into());
        }
        self.tokens.push(token);
        self.readout_bits.push([health.top1_logit.to_bits(), health.margin.to_bits(), health.lse.to_bits()]);
        Ok(())
    }
}

fn traces_match(divergence: &serde_json::Map<String, Value>) -> bool {
    divergence.values().all(|lanes| lanes.as_array().is_some_and(|lanes| lanes.iter().all(Value::is_null)))
}

fn shrinking_inputs(prompt: &[u32], steps: usize, width: usize, mtp: bool) -> Result<Vec<(&[u32], usize)>> {
    if prompt.len() < width {
        return Err("shrinking-width probe needs at least one prompt token per lane".into());
    }
    let min_steps = if mtp { 2 } else { 1 };
    // The last lane can keep verifying even if it commits two rows each tick while
    // every shorter lane commits only one.
    let long_steps = steps.max(min_steps * (width + usize::from(mtp)));
    Ok((0..width).map(|lane| {
        let budget = if lane + 1 == width { long_steps } else { min_steps + lane };
        (&prompt[lane..], budget)
    }).collect())
}

struct Gate {
    model_path: PathBuf,
    sparse_nax: bool,
    wired_limit: Option<u64>,
    model: OnceCell<TextModel>,
    chat: Option<chat::Chat>,
    plan: Plan,
    draft: Option<(DFlash2Manifest, DraftQuant, TargetArchSpec)>,
    rows: usize,
    verify_steps: Cell<u64>,
    max_verify_rows: Cell<usize>,
}

struct WideCohort<'a> {
    sessions: Vec<TextSession<'a>>,
    seeds: Vec<u32>,
}

impl WideCohort<'_> {
    fn set_plan(&mut self, plan: Plan) -> Result<()> {
        for session in &mut self.sessions {
            session.set_plan(plan)?;
        }
        Ok(())
    }

    fn savepoints(&mut self) -> Result<Vec<SavepointId>> {
        self.sessions.iter_mut().map(|session| Ok(session.savepoint()?)).collect()
    }

    fn rollback(&mut self, marks: &[SavepointId]) -> Result<()> {
        for (session, &mark) in self.sessions.iter_mut().zip(marks) {
            session.rollback(mark)?;
        }
        Ok(())
    }

    fn commit(&mut self, marks: &[SavepointId]) -> Result<()> {
        for (session, &mark) in self.sessions.iter_mut().zip(marks) {
            session.commit(mark)?;
        }
        Ok(())
    }
}

impl Gate {
    fn dsv41_wide(&self) -> bool {
        self.plan.contains(Plan::C_DS41_VERIFY_NAX)
    }

    fn batch_decode(
        &self, lanes: &mut [(&mut TextSession<'_>, u32)], health: Option<&mut [VfHealth]>,
        capture: Option<i32>,
    ) -> Result<Vec<u32>> {
        let model = self.model()?;
        let result = if let Some(slot) = capture {
            model.decode_dsv41_batch_capture(lanes, slot)
        } else if let Some(health) = health {
            model.decode_batch_observed(lanes, None, health)
        } else {
            model.decode_batch_greedy(lanes)
        }?;
        self.max_verify_rows.set(self.max_verify_rows.get().max(lanes.len()));
        Ok(result)
    }

    fn wide_cohort<'a>(
        &'a self, prompts: &[(&[u32], usize)], plan: Plan, capture: Option<i32>,
    ) -> Result<WideCohort<'a>> {
        let width = prompts.len().max(DEEPSEEK_WIDE_ROWS);
        let mut cohort = WideCohort {
            sessions: Vec::with_capacity(width),
            seeds: Vec::with_capacity(width),
        };
        for (lane, &(prompt, context)) in prompts.iter().cycle().take(width).enumerate() {
            let mut session = self.session(context, plan)?;
            let seed = match capture.filter(|_| lane == 0) {
                Some(slot) => session.prefill_capture(prompt, slot)?,
                None => session.prefill(prompt)?.token_id,
            };
            cohort.seeds.push(seed);
            cohort.sessions.push(session);
        }
        Ok(cohort)
    }

    fn wide_decode(
        &self, cohort: &mut WideCohort<'_>, tokens: &[u32], health: Option<&mut [VfHealth]>,
        capture: Option<i32>,
    ) -> Result<Vec<u32>> {
        let mut lanes: Vec<_> = cohort.sessions.iter_mut().zip(tokens.iter().copied().cycle()).collect();
        self.batch_decode(&mut lanes, health, capture)
    }

    fn dflash_qmv(&self) -> bool {
        self.draft.is_some() && self.plan.contains(Plan::C_VERIFY_NAX_QMV)
    }

    fn with_stacked_dflash_block<T>(&self, verify: impl FnOnce() -> Result<T>) -> Result<T> {
        let prior = (self.dflash_qmv() && self.plan.contains(Plan::C_VERIFY_NAX_SDPA))
            .then(|| nax_verify_sdpa_calls_by_width()[MTP_VERIFY_ROWS]);
        let result = verify()?;
        if prior.is_some_and(|before| nax_verify_sdpa_calls_by_width()[MTP_VERIFY_ROWS] <= before) {
            return Err("DFlash2 block did not exercise eight-row NAX SDPA".into());
        }
        Ok(result)
    }

    fn model(&self) -> Result<&TextModel> {
        if let Some(m) = self.model.get() {
            return Ok(m);
        }
        let checkpoint = load_policy::Checkpoint::probe(&self.model_path);
        let mut loaded = if self.dsv41_wide() && checkpoint.deepseek41 {
            TextModel::load_deepseek41_with_mtp(&self.model_path, DEEPSEEK_MAX_WIDE_ROWS, None, Some(false))?
        } else if self.sparse_nax {
            TextModel::load_glm_sparse_nax(&self.model_path)?
        } else if let Some(limit) = self.wired_limit.filter(|_| checkpoint.manages_wired_budget()) {
            checkpoint.load_with_family_wired_budget(&self.model_path, limit)?
        } else {
            TextModel::load(&self.model_path)?
        };
        if self.dsv41_wide() && loaded.kind() != ModelKind::DeepSeek41 {
            return Err("DeepSeek verify NAX probes require a DeepSeek-V4.1 model".into());
        }
        if let Some((manifest, quant, target)) = &self.draft {
            if self.plan.contains(Plan::C_VERIFY_NAX_SDPA) && !loaded.has_nax_sdpa() {
                return Err("DFlash2 NAX SDPA probes require a NAX GPU".into());
            }
            loaded.load_dflash2(manifest.clone(), *quant, target)?;
            if self.dflash_qmv() && !loaded.has_qwen27_dflash2_nax_qmv() {
                return Err("DFlash2 NAX projection probes require a Q4 draft with eight rows and supported affine target projections on a NAX GPU".into());
            }
        }
        let _ = self.model.set(loaded);
        Ok(self.model.get().expect("model initialized"))
    }

    fn session(&self, context: usize, plan: Plan) -> Result<TextSession<'_>> {
        let mut session = self.model()?.session(context + self.rows.saturating_sub(1))?;
        session.set_plan(plan)?;
        if self.draft.is_some() {
            session.set_preserve_dflash_on_savepoint(true);
            session.enable_dflash2()?;
            session.qwen27_dflash2_bypass_backoff();
        }
        Ok(session)
    }

    fn draft_steps(
        &self, lanes: &mut [(&mut TextSession<'_>, u32, usize)],
    ) -> Result<Vec<(Vec<u32>, Vec<u32>)>> {
        let greedy = SamplingSpec::default();
        let mut blocks = Vec::with_capacity(lanes.len());
        let mut before = Vec::with_capacity(lanes.len());
        for (session, anchor, _) in lanes.iter_mut() {
            if !session.dflash2_has_draft() && !session.dflash2_propose(*anchor, &greedy)? {
                return Err("DFlash2 proposal could not arm a full verify block".into());
            }
            blocks.push(session.qwen27_dflash2_pending_inputs(*anchor, self.rows)
                .ok_or("DFlash2 proposal did not supply a full verify block")?);
            before.push(session.dflash2_stats());
        }
        let steps = if let [lane] = lanes {
            vec![self.with_stacked_dflash_block(|| Ok(lane.0.dflash2_verify_step(lane.1, self.rows, &greedy)?))?]
        } else {
            let mut inputs: Vec<_> = lanes
                .iter_mut()
                .map(|(session, anchor, rows)| (&mut **session, *anchor, *rows, &greedy))
                .collect();
            self.model()?.dflash2_verify_qwen27_batch(&mut inputs)?
        };
        for ((session, _, _), previous) in lanes.iter().zip(before) {
            let after = session.dflash2_stats();
            if after.verify_steps - previous.verify_steps != 1
                || after.draft_tokens - previous.draft_tokens != (self.rows - 1) as u64
            {
                return Err("DFlash2 did not verify the requested number of rows".into());
            }
        }
        self.verify_steps.set(self.verify_steps.get() + steps.len() as u64);
        Ok(blocks.into_iter().zip(steps).map(|(ids, step)| (ids, step.committed().to_vec())).collect())
    }

    fn draft_generate(
        &self, lanes: &mut [(&mut TextSession<'_>, u32, usize)], max_tokens: usize, eos: &[u32],
    ) -> Result<Vec<Vec<u32>>> {
        let mut outputs = vec![Vec::new(); lanes.len()];
        let mut active: Vec<_> = lanes.iter_mut().enumerate().filter_map(|(i, (s, seed, _))| {
            if eos.contains(seed) || max_tokens == 0 { return None; }
            outputs[i].push(*seed);
            (max_tokens > 1).then_some((i, (&mut **s, *seed, self.rows)))
        }).collect();
        while !active.is_empty() {
            let mut batch: Vec<_> = active.iter_mut().map(|(_, (s, seed, rows))| (&mut **s, *seed, *rows)).collect();
            let blocks = self.draft_steps(&mut batch)?;
            for ((i, (_, seed, _)), (_, committed)) in active.iter_mut().zip(blocks) {
                for token in committed {
                    *seed = token;
                    if eos.contains(&token) || outputs[*i].len() == max_tokens { break; }
                    outputs[*i].push(token);
                }
            }
            active.retain(|(i, (_, seed, _))| outputs[*i].len() < max_tokens && !eos.contains(seed));
        }
        Ok(outputs)
    }

    fn draft_trajectory(
        &self, session: &mut TextSession<'_>, seed: u32, steps: usize, mut at_boundary: impl FnMut(
            &mut TextSession<'_>, usize,
        ) -> Result<()>,
    ) -> Result<Vec<(Vec<u32>, Vec<u32>)>> {
        let mut blocks = Vec::new();
        let (mut token, mut total) = (seed, 0);
        while total < steps {
            let block = self.draft_steps(&mut [(session, token, self.rows)])?.pop().expect("one block");
            token = *block.1.last().ok_or("DFlash2 did not commit any rows")?;
            total += block.1.len();
            at_boundary(session, total)?;
            blocks.push(block);
        }
        Ok(blocks)
    }

    fn observed_run(session: &mut TextSession<'_>, seed: u32, steps: usize) -> Result<Vec<(u32, VfHealth)>> {
        let model = session_model(session);
        let mut token = seed;
        let mut out = Vec::with_capacity(steps);
        for _ in 0..steps {
            let mut health = [VfHealth::default()];
            token = model.decode_batch_observed(&mut [(&mut *session, token)], None, &mut health)?[0];
            out.push((token, health[0]));
        }
        Ok(out)
    }

    fn rollback(&self, id: &str, prompt: &[u32], steps: usize) -> Result<Value> {
        if steps == 0 {
            return Err("rollback needs at least one step".into());
        }
        if self.dsv41_wide() {
            let mut cohort = self.wide_cohort(&[(prompt, probe_context(prompt, steps)?)], self.plan, None)?;
            let marks = cohort.savepoints()?;
            let run = |cohort: &mut WideCohort<'_>| -> Result<Vec<_>> {
                let mut tokens = cohort.seeds.clone();
                let mut trace = Vec::with_capacity(steps);
                for _ in 0..steps {
                    let mut health = [VfHealth::default(); DEEPSEEK_WIDE_ROWS];
                    tokens = self.wide_decode(cohort, &tokens, Some(&mut health), None)?;
                    trace.push(tokens.iter().zip(health).map(|(&token, h)| {
                        (token, h.top1_logit.to_bits(), h.margin.to_bits(), h.lse.to_bits(), h.finite)
                    }).collect::<Vec<_>>());
                }
                Ok(trace)
            };
            let first = run(&mut cohort)?;
            cohort.rollback(&marks)?;
            let second = run(&mut cohort)?;
            cohort.commit(&marks)?;
            let mismatches = first.iter().flatten().zip(second.iter().flatten())
                .filter(|(a, b)| a != b).count();
            return Ok(json!({"id": id, "op": "rollback", "steps": steps, "bit_mismatches": mismatches}));
        }
        let mut session = self.session(prompt.len() + steps + 1, self.plan)?;
        let seed = session.prefill(prompt)?.token_id;
        let frontier = session.savepoint()?;
        if self.draft.is_some() {
            let first = self.draft_trajectory(&mut session, seed, steps, |_, _| Ok(()))?;
            session.state_probe_capture(0)?;
            session.rollback(frontier)?;
            let second = self.draft_trajectory(&mut session, seed, steps, |_, _| Ok(()))?;
            let mismatches = usize::from(first != second) + usize::from(!session.state_probe_equal(0)?);
            session.commit(frontier)?;
            return Ok(json!({"id": id, "op": "rollback", "steps": steps, "bit_mismatches": mismatches}));
        }
        let first = Self::observed_run(&mut session, seed, steps)?;
        session.rollback(frontier)?;
        let second = Self::observed_run(&mut session, seed, steps)?;
        session.commit(frontier)?;
        let bits = |h: &VfHealth| (h.top1_logit.to_bits(), h.margin.to_bits(), h.lse.to_bits(), h.finite);
        let mismatches = first.iter().zip(&second)
            .filter(|((ta, ha), (tb, hb))| ta != tb || bits(ha) != bits(hb))
            .count();
        Ok(json!({"id": id, "op": "rollback", "steps": steps, "bit_mismatches": mismatches}))
    }

    fn prefill_differs(&self) -> bool {
        !self.plan.for_prefill().is_exact()
    }

    fn wide_teacher_stats<'a>(
        &'a self, prompt: &[u32], ctx: usize, cohort: &mut WideCohort<'a>, targets: &[u32],
        seed_target: Option<u32>,
    ) -> Result<Vec<DualStats>> {
        let mut stats = Vec::with_capacity(targets.len() - 1 + usize::from(seed_target.is_some()));
        if self.prefill_differs() {
            let mut exact = self.wide_cohort(&[(prompt, ctx)], Plan::EXACT, seed_target.map(|_| 0))?;
            if let Some(target) = seed_target {
                stats.push(TextSession::compare_captured(
                    &mut exact.sessions[0], &mut cohort.sessions[0], Some(target),
                )?);
            }
            for pair in targets.windows(2) {
                self.wide_decode(&mut exact, &pair[..1], None, Some(0))?;
                self.wide_decode(cohort, &pair[..1], None, Some(1))?;
                stats.push(TextSession::compare_captured(
                    &mut exact.sessions[0], &mut cohort.sessions[0], Some(pair[1]),
                )?);
            }
        } else {
            // Keep the exact frontier after each comparison. Each tick owns one turn mark.
            for pair in targets.windows(2) {
                let marks = cohort.savepoints()?;
                cohort.set_plan(self.plan)?;
                self.wide_decode(cohort, &pair[..1], None, Some(1))?;
                cohort.rollback(&marks)?;
                cohort.set_plan(Plan::EXACT)?;
                self.wide_decode(cohort, &pair[..1], None, Some(0))?;
                cohort.commit(&marks)?;
                stats.push(cohort.sessions[0].compare_decode_captures(Some(pair[1]))?);
            }
        }
        Ok(stats)
    }

    fn teacher(&self, id: &str, prompt: &[u32], targets: &[u32]) -> Result<Value> {
        let requested_transitions =
            teacher_transitions(targets.len(), self.draft.is_some().then_some(self.rows))?;
        let ctx = prompt.len() + targets.len() + 1;
        if self.dsv41_wide() {
            let seed_target = self.prefill_differs().then_some(targets[0]);
            let seed_steps = usize::from(seed_target.is_some());
            let mut cohort = self.wide_cohort(&[(prompt, ctx)], self.plan, seed_target.map(|_| 1))?;
            let first_depth = prompt.len().saturating_sub(seed_steps);
            let steps: Vec<_> = self.wide_teacher_stats(prompt, ctx, &mut cohort, targets, seed_target)?
                .into_iter().enumerate().map(|(index, stats)| {
                    json!({"depth": first_depth + index, "stats": stats})
                }).collect();
            return Ok(json!({"id": id, "op": "teacher", "steps": steps,
                "requested_transitions": requested_transitions, "evaluated_transitions": steps.len() - seed_steps}));
        }
        if self.prefill_differs() {
            let mut exact = self.session(ctx, Plan::EXACT)?;
            let mut cand = self.session(ctx, self.plan)?;
            let mut steps = Vec::with_capacity(targets.len());
            exact.prefill_capture(prompt, 0)?;
            cand.prefill_capture(prompt, 1)?;
            let seed_stats = TextSession::compare_captured(&mut exact, &mut cand, Some(targets[0]))?;
            steps.push(json!({"depth": prompt.len().saturating_sub(1), "stats": seed_stats}));
            for (index, pair) in targets.windows(2).enumerate() {
                let depth = prompt.len() + index;
                exact.decode_greedy_capture(pair[0], 0)?;
                cand.decode_greedy_capture(pair[0], 1)?;
                let stats = TextSession::compare_captured(&mut exact, &mut cand, Some(pair[1]))?;
                steps.push(json!({"depth": depth, "stats": stats}));
            }
            // The seed scores the prefill readout before the first target transition.
            return Ok(json!({
                "id": id, "op": "teacher", "steps": steps,
                "requested_transitions": requested_transitions, "evaluated_transitions": steps.len() - 1,
            }));
        }
        let mut session = self.session(ctx, Plan::EXACT)?;
        session.prefill(prompt)?;
        let mut steps = Vec::with_capacity(requested_transitions);
        if self.draft.is_some() {
            for (block, ids) in targets[..requested_transitions].chunks_exact(self.rows).enumerate() {
                let offset = block * self.rows;
                let (_, stats) = self.with_stacked_dflash_block(|| Ok(session.qwen27_dflash2_dual_block(
                    ids, &targets[offset + 1..offset + 1 + self.rows], self.rows, self.plan,
                )?))?;
                self.verify_steps.set(self.verify_steps.get() + 1);
                for (row_idx, stats) in stats.into_iter().enumerate() {
                    steps.push(json!({"depth": prompt.len() + offset + row_idx, "row_idx": row_idx, "stats": stats}));
                }
            }
        } else {
            for (index, pair) in targets.windows(2).enumerate() {
                let depth = prompt.len() + index;
                let (_, stats) = session.dual_decode(pair[0], self.plan, Some(pair[1]))?;
                steps.push(json!({"depth": depth, "stats": stats}));
            }
        }
        Ok(json!({
            "id": id, "op": "teacher", "steps": steps,
            "requested_transitions": requested_transitions, "evaluated_transitions": steps.len(),
        }))
    }

    fn fr256(&self, id: &str, prompt: &[u32], steps: usize, every: usize) -> Result<Value> {
        if steps == 0 || every == 0 || steps / every > 64 {
            return Err("fr256 needs 1..=64 probes".into());
        }
        let ctx = prompt.len() + 2 * steps + 2;
        let track_state = self.model()?.has_recurrent_state();
        if self.dsv41_wide() {
            let mut cohort = self.wide_cohort(&[(prompt, ctx)], self.plan, None)?;
            let marks = cohort.savepoints()?;
            let mut tokens = cohort.seeds.clone();
            let mut trajectory = vec![tokens[0]];
            for _ in 0..steps {
                tokens = self.wide_decode(&mut cohort, &tokens, None, None)?;
                trajectory.push(tokens[0]);
            }
            cohort.rollback(&marks)?;
            cohort.commit(&marks)?;
            let records = self.wide_teacher_stats(prompt, ctx, &mut cohort, &trajectory, None)?;
            return Ok(json!({"id": id, "op": "fr256", "has_recurrent_state": false,
                "steps": records, "states": [], "trajectory": trajectory}));
        }
        if self.prefill_differs() {
            let mut cand = self.session(ctx, self.plan)?;
            let seed = cand.prefill(prompt)?.token_id;
            let frontier = cand.savepoint()?;
            let mut trajectory = vec![seed];
            for _ in 0..steps {
                let next = cand.decode_greedy(*trajectory.last().expect("seed"))?;
                trajectory.push(next);
            }
            cand.rollback(frontier)?;
            let mut exact = self.session(ctx, Plan::EXACT)?;
            exact.prefill(prompt)?;
            let mut records = Vec::with_capacity(steps);
            let mut distances = Vec::new();
            for step in 0..steps {
                exact.decode_greedy_capture(trajectory[step], 0)?;
                cand.decode_greedy_capture(trajectory[step], 1)?;
                let stats = TextSession::compare_captured(&mut exact, &mut cand, Some(trajectory[step + 1]))?;
                records.push(json!(stats));
                if track_state && (step + 1) % every == 0 {
                    let distance = TextSession::compare_state(&exact, &cand)?;
                    distances.push(json!({"step": step + 1, "relative_frobenius": distance}));
                }
            }
            cand.commit(frontier)?;
            return Ok(json!({
                "id": id,
                "op": "fr256",
                "has_recurrent_state": track_state,
                "steps": records,
                "states": distances,
                "trajectory": trajectory,
            }));
        }
        let mut session = self.session(ctx, self.plan)?;
        let seed = session.prefill(prompt)?.token_id;
        let frontier = session.savepoint()?;
        if self.draft.is_some() {
            let (mut next, mut boundaries) = (every, Vec::new());
            let blocks = self.draft_trajectory(&mut session, seed, steps, |session, total| {
                if track_state && next <= steps.min(total) {
                    session.state_probe_capture(boundaries.len() as u32)?;
                    boundaries.push(total);
                    next = (total / every + 1) * every;
                }
                Ok(())
            })?;
            session.rollback(frontier)?;
            session.set_plan(Plan::EXACT)?;
            let (mut records, mut distances, mut trajectory) = (Vec::new(), Vec::new(), vec![seed]);
            for (ids, committed) in &blocks {
                let (_, stats) = self.with_stacked_dflash_block(|| {
                    Ok(session.qwen27_dflash2_dual_block(ids, committed, committed.len(), self.plan)?)
                })?;
                for (row_idx, stats) in stats.into_iter().enumerate() {
                    let mut row = serde_json::to_value(stats)?;
                    row["row_idx"] = json!(row_idx);
                    records.push(row);
                }
                trajectory.extend(committed);
                if boundaries.get(distances.len()) == Some(&records.len()) {
                    let distance = session.state_probe_distance(distances.len() as u32)?;
                    distances.push(json!({"step": records.len(), "relative_frobenius": distance}));
                }
            }
            session.commit(frontier)?;
            return Ok(json!({"id": id, "op": "fr256", "has_recurrent_state": track_state,
                "steps": records, "states": distances, "trajectory": trajectory,
                "block_inputs": blocks.iter().map(|b| &b.0).collect::<Vec<_>>(),
                "committed": blocks.iter().map(|b| b.1.len()).collect::<Vec<_>>() }));
        }
        // Candidate free run y_L with state probes.
        let mut trajectory = vec![seed];
        for step in 0..steps {
            let next = session.decode_greedy(*trajectory.last().expect("seed"))?;
            trajectory.push(next);
            if track_state && (step + 1) % every == 0 {
                session.state_probe_capture(((step + 1) / every - 1) as u32)?;
            }
        }
        // Exact teacher forcing of y_L from the same frontier.
        session.rollback(frontier)?;
        session.set_plan(Plan::EXACT)?;
        let mut records = Vec::with_capacity(steps);
        let mut distances = Vec::new();
        for step in 0..steps {
            let (_, stats) = session.dual_decode(trajectory[step], self.plan, Some(trajectory[step + 1]))?;
            records.push(json!(stats));
            if track_state && (step + 1) % every == 0 {
                let distance = session.state_probe_distance(((step + 1) / every - 1) as u32)?;
                distances.push(json!({"step": step + 1, "relative_frobenius": distance}));
            }
        }
        if track_state {
            session.state_probe_clear()?;
        }
        session.commit(frontier)?;
        Ok(json!({
            "id": id,
            "op": "fr256",
            "has_recurrent_state": track_state,
            "steps": records,
            "states": distances,
            "trajectory": trajectory,
        }))
    }

    fn greedy_trajectory(&self, prompt: &[u32], steps: usize) -> Result<(u32, Vec<u32>)> {
        let mut session = self.session(probe_context(prompt, steps)?, self.plan)?;
        let seed = session.prefill(prompt)?.token_id;
        let mut token = seed;
        let mut tokens = Vec::with_capacity(steps);
        for _ in 0..steps {
            token = session.decode_greedy(token)?;
            tokens.push(token);
        }
        Ok((seed, tokens))
    }

    fn width_trajectories(&self, specs: &[(&[u32], usize)]) -> Result<Vec<ProbeTrace>> {
        let mut lanes = Vec::with_capacity(specs.len());
        let observed = self.draft.is_none()
            && self.plan.intersects(Plan::NAX_VERIFY_PROJECTIONS | Plan::C_VERIFY_NAX_SDPA);
        for (slot, &(prompt, steps)) in specs.iter().enumerate() {
            let mut session = self.session(probe_context(prompt, steps)?, self.plan)?;
            let seed = session.prefill(prompt)?.token_id;
            lanes.push((slot, session, ProbeTrace { seed, ..ProbeTrace::default() }));
        }
        while lanes.iter().any(|(slot, _, trace)| trace.tokens.len() < specs[*slot].1) {
            let mut active: Vec<_> = lanes.iter_mut().filter(|(slot, _, trace)| trace.tokens.len() < specs[*slot].1)
                .collect();
            let mut inputs: Vec<_> = active.iter_mut().map(|(_, session, trace)| {
                (session, trace.tokens.last().copied().unwrap_or(trace.seed))
            }).collect();
            let mut health = vec![VfHealth::default(); inputs.len()];
            let next = self.batch_decode(&mut inputs, observed.then_some(health.as_mut_slice()), None)?;
            if next.len() != active.len() {
                return Err("width probe returned the wrong number of decode lanes".into());
            }
            for (((_, _, trace), token), health) in active.into_iter().zip(next).zip(health) {
                if observed {
                    trace.push_decode(token, health)?;
                } else {
                    trace.tokens.push(token);
                }
            }
            lanes.rotate_left(1);
        }
        lanes.sort_by_key(|(slot, _, _)| *slot);
        Ok(lanes.into_iter().map(|(_, _, trace)| trace).collect())
    }

    fn width(&self, id: &str, prompt: &[u32], steps: usize, widths: &[usize]) -> Result<Value> {
        if steps == 0 {
            return Err("width needs at least one step".into());
        }
        let max_width = if self.dsv41_wide() { DEEPSEEK_MAX_WIDE_ROWS } else { 4 };
        validate_widths(widths, max_width)?;
        if self.dsv41_wide() && !widths.iter().any(|&width| width >= DEEPSEEK_WIDE_ROWS) {
            return Err(format!("DeepSeek verify NAX probes require a width of at least {DEEPSEEK_WIDE_ROWS}").into());
        }
        if !widths.iter().any(|&width| width >= 2) {
            return Err("width needs at least one batch width of two or greater".into());
        }
        let mut first_by_width = serde_json::Map::new();
        let mut seeds_equal = true;
        let mut distinct_by_width = serde_json::Map::new();
        let mut calls_by_width = serde_json::Map::new();
        let mut sdpa_calls_by_width = serde_json::Map::new();
        let observed = self.plan.intersects(Plan::NAX_VERIFY_PROJECTIONS | Plan::C_VERIFY_NAX_SDPA);
        let mut bit_exact = true;
        if self.draft.is_some() {
            let mut single = self.session(probe_context(prompt, steps)?, self.plan)?;
            let seed = single.prefill(prompt)?.token_id;
            let plain = self.draft_trajectory(&mut single, seed, steps, |_, _| Ok(()))?;
            drop(single);
            let budget = plain.len().checked_mul(self.rows).ok_or("draft probe context exceeds the supported range")?;
            let context = probe_context(prompt, budget)?;
            for &width in widths {
                let mut lanes = Vec::with_capacity(width);
                for lane in 0..width {
                    let mut session = self.session(context, self.plan)?;
                    let token = session.prefill(prompt)?.token_id;
                    seeds_equal &= token == seed;
                    lanes.push((lane, session, token));
                }
                let mut divergence = vec![None; width];
                let mut offset = 0;
                let bucket = width * self.rows;
                let sdpa_before = nax_verify_sdpa_calls_by_width()[bucket];
                for expected in &plain {
                    let mut inputs: Vec<_> = lanes.iter_mut()
                        .map(|(_, session, token)| (session, *token, self.rows)).collect();
                    let blocks = self.draft_steps(&mut inputs)?;
                    if blocks.len() != width {
                        return Err("width probe returned the wrong number of draft lanes".into());
                    }
                    for ((lane, _, token), actual) in lanes.iter_mut().zip(blocks) {
                        if &actual != expected {
                            divergence[*lane].get_or_insert(offset);
                        }
                        *token = *actual.1.last().ok_or("empty DFlash2 verification")?;
                    }
                    offset += expected.1.len();
                    lanes.rotate_left(1);
                }
                first_by_width.insert(width.to_string(), json!(divergence));
                if self.plan == Plan::C_VERIFY_NAX_SDPA {
                    let hits = nax_verify_sdpa_calls_by_width()[bucket] - sdpa_before;
                    sdpa_calls_by_width.insert(width.to_string(), json!(hits));
                    let specs = shrinking_inputs(prompt, steps, width, true)?;
                    let mut distinct = Vec::with_capacity(width);
                    let mut expected = Vec::with_capacity(width);
                    for (ids, count) in specs {
                        let context = probe_context(ids, count.max(steps))?;
                        let mut single = self.session(context, self.plan)?;
                        let seed = single.prefill(ids)?.token_id;
                        expected.push(self.draft_generate(&mut [(&mut single, seed, self.rows)], steps + 1, &[])?.remove(0));
                        drop(single);
                        let mut session = self.session(context, self.plan)?;
                        let seed = session.prefill(ids)?.token_id;
                        distinct.push((session, seed));
                    }
                    let mut inputs: Vec<_> = distinct.iter_mut()
                        .map(|(session, seed)| (session, *seed, self.rows)).collect();
                    let generated = self.draft_generate(&mut inputs, steps + 1, &[])?;
                    let divergence: Vec<_> = generated.iter().zip(expected).map(|(actual, expected)| {
                        first_divergence(&expected, actual).map(|step| step.saturating_sub(1))
                    }).collect();
                    distinct_by_width.insert(width.to_string(), json!(divergence));
                }
            }
        } else {
            let reference = self.width_trajectories(&[(prompt, steps)])?.remove(0);
            for &width in widths {
                let qmv_calls = || nax_verify_calls_by_width().get(width).copied().unwrap_or_default();
                let sdpa_calls = || nax_verify_sdpa_calls_by_width().get(width).copied().unwrap_or_default();
                let before = qmv_calls();
                let sdpa_before = sdpa_calls();
                let traces = self.width_trajectories(&vec![(prompt, steps); width])?;
                let hits = qmv_calls() - before;
                let sdpa_hits = sdpa_calls() - sdpa_before;
                calls_by_width.insert(width.to_string(), json!(hits));
                sdpa_calls_by_width.insert(width.to_string(), json!(sdpa_hits));
                seeds_equal &= traces.iter().all(|trace| trace.seed == reference.seed);
                let divergence: Vec<_> = traces.iter().map(|trace| first_divergence(&reference.tokens, &trace.tokens)).collect();
                first_by_width.insert(width.to_string(), json!(divergence));
                bit_exact &= traces.iter().all(|trace| trace.readout_bits == reference.readout_bits);
                if observed {
                    let specs = shrinking_inputs(prompt, steps, width, false)?;
                    let traces = self.width_trajectories(&specs)?;
                    let mut divergence = Vec::with_capacity(width);
                    for (spec, trace) in specs.iter().zip(traces) {
                        let reference = self.width_trajectories(&[*spec])?.remove(0);
                        divergence.push(reference.divergence(&trace));
                        bit_exact &= trace.readout_bits == reference.readout_bits;
                    }
                    distinct_by_width.insert(width.to_string(), json!(divergence));
                }
            }
        }
        let token_match = seeds_equal && traces_match(&first_by_width) && traces_match(&distinct_by_width);
        Ok(json!({
            "id": id, "op": "width", "steps": steps, "widths": widths,
            "seeds_equal": seeds_equal, "first_divergence_by_width": first_by_width,
            "bit_exact_self_consistent": observed.then_some(bit_exact),
            "token_trajectory_match": token_match,
            "nax_verify_calls_by_width": calls_by_width,
            "nax_verify_sdpa_calls_by_width": sdpa_calls_by_width,
            "distinct_divergence_by_width": distinct_by_width,
        }))
    }

    fn mtp_trajectories(&self, specs: &[(&[u32], usize)], require_shrink: bool) -> Result<(Vec<ProbeTrace>, usize, u64, u64)> {
        let width = specs.len();
        let observed = self.plan.intersects(Plan::NAX_VERIFY_PROJECTIONS | Plan::C_VERIFY_NAX_SDPA);
        let model = self.model()?;
        let mut lanes = Vec::with_capacity(width);
        for (slot, &(prompt, steps)) in specs.iter().enumerate() {
            let mut session = self.session(probe_context(prompt, steps)?, self.plan)?;
            session.enable_mtp()?;
            let token = session.prefill(prompt)?.token_id;
            lanes.push((slot, session, None, ProbeTrace { seed: token, ..ProbeTrace::default() }));
        }
        let mut full_width_steps = 0;
        let mut singleton = false;
        let mut hits = 0;
        let mut sdpa_hits = 0;
        let mut submitted_by_lane = vec![0; width];
        while lanes.iter().any(|(slot, _, _, trace)| trace.tokens.len() < specs[*slot].1) {
            let mut inputs = Vec::with_capacity(width);
            for (slot, session, draft, trace) in &mut lanes {
                let remaining = specs[*slot].1 - trace.tokens.len();
                let token = trace.tokens.last().copied().unwrap_or(trace.seed);
                if remaining == 1 {
                    if observed {
                        let mut health = VfHealth::default();
                        let next = session.decode_greedy_observed(token, Some(&mut health))?;
                        trace.push_decode(next, health)?;
                    } else {
                        trace.tokens.push(session.decode_greedy(token)?);
                    }
                } else if remaining >= 2 {
                    let proposal = match draft.take() {
                        Some(proposal) => proposal,
                        None => session.mtp_draft(token)?,
                    };
                    inputs.push((session, token, proposal, if observed { 2 } else { remaining }));
                    submitted_by_lane[*slot] += 1;
                }
            }
            let submitted = inputs.len();
            let mut probabilities = observed.then(|| vec![[0.0; MTP_VERIFY_ROWS]; submitted]);
            let before = nax_verify_calls_by_width()[2 * width];
            let sdpa_before = nax_verify_sdpa_calls_by_width()[2 * width];
            let results = match submitted {
                0 => Vec::new(),
                1 => {
                    let (session, token, proposal, remaining) = &mut inputs[0];
                    let probabilities = probabilities.as_mut().map(|rows| &mut rows[0]);
                    vec![session.mtp_verify_observed(*token, *proposal, *remaining, probabilities)?]
                }
                _ => model.mtp_verify_batch_observed(&mut inputs, probabilities.as_deref_mut())?,
            };
            if submitted == width {
                hits += nax_verify_calls_by_width()[2 * width] - before;
                sdpa_hits += nax_verify_sdpa_calls_by_width()[2 * width] - sdpa_before;
                full_width_steps += 1;
            }
            singleton |= submitted == 1;
            drop(inputs);
            if results.len() != submitted {
                return Err("MTP verification returned the wrong number of lanes".into());
            }
            let active = lanes.iter_mut().filter(|(slot, _, _, trace)| trace.tokens.len() < specs[*slot].1);
            for (i, ((slot, _, draft, trace), step)) in active.zip(results).enumerate() {
                if step.count == 0 || step.count > specs[*slot].1 - trace.tokens.len() {
                    return Err("MTP verification returned an invalid commit count".into());
                }
                trace.tokens.extend_from_slice(step.committed());
                if let Some(rows) = &probabilities {
                    for &p in &rows[i][..step.count] {
                        if !(p > 0.0 && p <= 1.0) {
                            return Err("MTP verification returned an invalid token probability".into());
                        }
                        trace.readout_bits.push([p.to_bits(), 0, 0]);
                    }
                }
                *draft = step.proposal();
            }
            lanes.rotate_left(1);
        }
        if require_shrink && width > 1 && (full_width_steps == 0 || !singleton) {
            return Err(format!("MTP width {width} did not verify before and after shrinking").into());
        }
        lanes.sort_by_key(|(slot, _, _, _)| *slot);
        let mut traces = Vec::with_capacity(width);
        for (slot, session, _, trace) in lanes {
            let verifies = session.mtp_stats().verify_steps;
            if verifies == 0 || verifies != submitted_by_lane[slot] {
                return Err(format!("MTP verify count differs from submissions at width {width} lane {slot}").into());
            }
            traces.push(trace);
        }
        Ok((traces, full_width_steps, hits, sdpa_hits))
    }

    fn mtp(&mut self, id: &str, prompt: &[u32], steps: usize, widths: &[usize]) -> Result<Value> {
        if steps < 2 {
            return Err("mtp needs at least two steps".into());
        }
        validate_widths(widths, 4)?;
        if self.dsv41_wide() {
            return Err("native MTP probes do not support the DeepSeek verify NAX plan".into());
        }
        if self.draft.is_some() {
            return Err("mtp probes require the native draft head without --draft-model".into());
        }
        if !self.model.get().is_some_and(TextModel::mtp_loaded) {
            // Release the previous model first so the two copies of its weights never overlap.
            drop(self.model.take());
            let loaded = if self.sparse_nax {
                TextModel::load_glm_sparse_nax_mtp(&self.model_path)?
            } else if let Some(limit) = self.wired_limit
                .filter(|_| load_policy::Checkpoint::probe(&self.model_path).bailing)
            {
                TextModel::load_bailing_for_context(&self.model_path, 1, true, 0, Some(limit))?
            } else {
                TextModel::load_mtp(&self.model_path)?
            };
            let _ = self.model.set(loaded);
        }
        let model = self.model()?;
        if !model.mtp_loaded() || !self.plan.allows_mtp(model.kind()) {
            return Err("mtp requires a loaded native head and a compatible decode plan".into());
        }

        let (seed, plain) = self.greedy_trajectory(prompt, steps)?;
        let observed = self.plan.intersects(Plan::NAX_VERIFY_PROJECTIONS | Plan::C_VERIFY_NAX_SDPA);
        let reference = observed.then(|| self.mtp_trajectories(&[(prompt, steps)], false)).transpose()?
            .map(|(mut traces, _, _, _)| traces.remove(0));
        let mut first_by_width = serde_json::Map::new();
        let mut verify_by_width = serde_json::Map::new();
        let mut distinct_by_width = serde_json::Map::new();
        let mut calls_by_width = serde_json::Map::new();
        let mut sdpa_calls_by_width = serde_json::Map::new();
        let mut seeds_equal = true;
        let mut bit_exact = true;
        for &width in widths {
            let (traces, full_width_steps, hits, sdpa_hits) =
                self.mtp_trajectories(&vec![(prompt, steps); width], false)?;
            seeds_equal &= traces.iter().all(|trace| trace.seed == seed);
            let divergence: Vec<_> = traces.iter().map(|trace| first_divergence(&plain, &trace.tokens)).collect();
            first_by_width.insert(width.to_string(), json!(divergence));
            verify_by_width.insert(width.to_string(), json!(full_width_steps));
            calls_by_width.insert(width.to_string(), json!(hits));
            sdpa_calls_by_width.insert(width.to_string(), json!(sdpa_hits));
            if let Some(reference) = &reference {
                bit_exact &= traces.iter().all(|trace| trace.readout_bits == reference.readout_bits);
                let specs = shrinking_inputs(prompt, steps, width, true)?;
                let (traces, _, _, _) = self.mtp_trajectories(&specs, true)?;
                let mut divergence = Vec::with_capacity(width);
                for (spec, trace) in specs.iter().zip(traces) {
                    let (mut single, _, _, _) = self.mtp_trajectories(&[*spec], false)?;
                    let reference = single.remove(0);
                    divergence.push(reference.divergence(&trace));
                    bit_exact &= trace.readout_bits == reference.readout_bits;
                }
                distinct_by_width.insert(width.to_string(), json!(divergence));
            }
        }
        let token_match = seeds_equal && traces_match(&first_by_width) && traces_match(&distinct_by_width);
        Ok(json!({
            "id": id, "op": "mtp", "steps": steps, "widths": widths, "seeds_equal": seeds_equal,
            "first_divergence_by_width": first_by_width, "mtp_verify_steps_by_width": verify_by_width,
            "bit_exact_self_consistent": observed.then_some(bit_exact),
            "token_trajectory_match": token_match,
            "nax_verify_calls_by_width": calls_by_width,
            "nax_verify_sdpa_calls_by_width": sdpa_calls_by_width,
            "distinct_divergence_by_width": distinct_by_width,
        }))
    }

    fn needles(&self, id: &str, prompt: &[u32], questions: &[Question]) -> Result<Value> {
        let longest = questions.iter().map(|q| q.ids.len() + q.answer.len()).max().unwrap_or(0);
        if self.dsv41_wide() {
            let mut cohort = self.wide_cohort(&[(prompt, probe_context(prompt, longest)?)], self.plan, None)?;
            let marks = cohort.savepoints()?;
            let mut hits = Vec::with_capacity(questions.len());
            for question in questions {
                let mut tokens = self.wide_extend(&mut cohort, &[&question.ids])?;
                let mut generated = vec![tokens[0]];
                while generated.len() < question.answer.len() {
                    tokens = self.wide_decode(&mut cohort, &tokens, None, None)?;
                    generated.push(tokens[0]);
                }
                hits.push(generated == question.answer);
                cohort.rollback(&marks)?;
            }
            cohort.commit(&marks)?;
            return Ok(json!({"id": id, "op": "needles", "hits": hits}));
        }
        let mut session = self.session(prompt.len() + longest + 1, self.plan)?;
        session.prefill(prompt)?;
        let frontier = session.savepoint()?;
        let mut hits = Vec::with_capacity(questions.len());
        for question in questions {
            let mut token = session.extend_greedy(&question.ids)?;
            let mut generated = vec![token];
            if self.draft.is_some() {
                generated = self.draft_generate(&mut [(&mut session, token, self.rows)], question.answer.len(), &[])?
                    .pop().expect("one lane");
            }
            while self.draft.is_none() && generated.len() < question.answer.len() {
                token = session.decode_greedy(token)?;
                generated.push(token);
            }
            hits.push(generated == question.answer);
            session.rollback(frontier)?;
        }
        session.commit(frontier)?;
        Ok(json!({"id": id, "op": "needles", "hits": hits}))
    }

    fn wide_extend(&self, cohort: &mut WideCohort<'_>, suffixes: &[&[u32]]) -> Result<Vec<u32>> {
        // Decode the final prompt token in the cohort so the first answer token
        // also tests the wide route when the generation ends immediately.
        let mut tokens = Vec::with_capacity(cohort.sessions.len());
        for (session, suffix) in cohort.sessions.iter_mut().zip(suffixes.iter().cycle()) {
            let (&last, prefix) = suffix.split_last().ok_or("wide decode needs a nonempty prompt suffix")?;
            if !prefix.is_empty() {
                session.extend_greedy(prefix)?;
            }
            tokens.push(last);
        }
        self.wide_decode(cohort, &tokens, None, None)
    }

    fn wide_responses(
        &self, prompts: &[(&[u32], usize)], suffixes: &[Vec<&[u32]>], max_tokens: usize, plan: Plan,
    ) -> Result<Vec<Vec<String>>> {
        let chat = self.chat.as_ref().ok_or("wide session probes require tokenizer.json")?;
        let mut cohort = self.wide_cohort(prompts, plan, None)?;
        let marks = cohort.savepoints()?;
        let rounds = suffixes.iter().map(Vec::len).max().unwrap_or(0);
        let mut responses = Vec::with_capacity(rounds);
        for round in 0..rounds {
            let suffixes: Vec<_> = suffixes.iter().map(|items| items[round % items.len()]).collect();
            let mut tokens = self.wide_extend(&mut cohort, &suffixes)?;
            let mut eos = vec![false; prompts.len()];
            let mut output = vec![Vec::new(); prompts.len()];
            for step in 0..max_tokens {
                for (i, ids) in output.iter_mut().enumerate() {
                    eos[i] |= chat.eos_token_ids.contains(&tokens[i]);
                    if !eos[i] {
                        ids.push(tokens[i]);
                    }
                }
                if step + 1 == max_tokens || eos.iter().all(|&done| done) {
                    break;
                }
                tokens = self.wide_decode(&mut cohort, &tokens, None, None)?;
            }
            let texts = output.iter().map(|ids| {
                chat.tokenizer.decode(ids, true).map_err(|e| e.to_string().into())
            }).collect::<Result<Vec<_>>>()?;
            responses.push(texts);
            cohort.rollback(&marks)?;
        }
        cohort.commit(&marks)?;
        Ok(responses)
    }

    fn session_prefix(
        &self,
        id: &str,
        prefix: &str,
        questions: &[SessionQuestion],
        thinking: bool,
        max_tokens: usize,
    ) -> Result<Value> {
        let chat = self.chat.as_ref().ok_or("session_prefix requires a model directory with tokenizer.json")?;
        if questions.is_empty() {
            return Err("session_prefix requires at least one question".into());
        }
        let mut full_prompts = Vec::with_capacity(questions.len());
        for q in questions {
            let merged = format!("{prefix}\n\n{}", q.question);
            let (_, ids) = chat.prompt(&merged, None, 0, thinking).map_err(|e| e.to_string())?;
            if ids.len() < 2 {
                return Err("session_prefix prompt too short".into());
            }
            full_prompts.push(ids);
        }
        let min_len = full_prompts.iter().map(Vec::len).min().unwrap_or(0);
        let max_len = full_prompts.iter().map(Vec::len).max().unwrap_or(0);
        let mut lcp = 0;
        while lcp + 1 < min_len {
            let tok = full_prompts[0][lcp];
            if full_prompts[1..].iter().all(|p| p[lcp] == tok) {
                lcp += 1;
            } else {
                break;
            }
        }
        if lcp == 0 {
            lcp = 1;
        }
        let shared = &full_prompts[0][..lcp];
        if self.dsv41_wide() {
            let prompts = [(shared, max_len + max_tokens + 4)];
            let suffixes = [full_prompts.iter().map(|ids| &ids[lcp..]).collect()];
            let exact = self.wide_responses(&prompts, &suffixes, max_tokens, Plan::EXACT)?;
            let candidate = self.wide_responses(&prompts, &suffixes, max_tokens, self.plan)?;
            let results: Vec<_> = questions.iter().zip(exact.iter().zip(&candidate)).map(|(q, (ex, ca))| {
                json!({"question_id": q.question_id, "exact_response": ex[0], "candidate_response": ca[0]})
            }).collect();
            return Ok(json!({"id": id, "op": "session_prefix", "shared_tokens": lcp, "results": results}));
        }
        let decode_until_eos = |sess: &mut TextSession<'_>, seed: u32, candidate: bool| -> Result<String> {
            if candidate && self.draft.is_some() {
                let ids = self.draft_generate(&mut [(sess, seed, self.rows)], max_tokens, &chat.eos_token_ids)?;
                return chat.tokenizer.decode(&ids[0], true).map_err(|e| e.to_string().into());
            }
            let mut ids = Vec::with_capacity(max_tokens);
            ids.push(seed);
            if !chat.eos_token_ids.contains(&seed) {
                let mut cur = seed;
                while ids.len() < max_tokens {
                    cur = sess.decode_greedy(cur)?;
                    if chat.eos_token_ids.contains(&cur) {
                        break;
                    }
                    ids.push(cur);
                }
            } else {
                ids.clear();
            }
            chat.tokenizer.decode(&ids, true).map_err(|e| e.to_string().into())
        };

        if self.prefill_differs() {
            let run_pass = |plan: Plan, candidate: bool| -> Result<Vec<String>> {
                let mut session = self.session(max_len + max_tokens + 4, plan)?;
                session.prefill(shared)?;
                let prefix_frontier = session.savepoint()?;
                let mut outs = Vec::with_capacity(questions.len());
                for full in &full_prompts {
                    let suffix = &full[lcp..];
                    let seed = session.extend_greedy(suffix)?;
                    outs.push(decode_until_eos(&mut session, seed, candidate)?);
                    session.rollback(prefix_frontier)?;
                }
                session.commit(prefix_frontier)?;
                Ok(outs)
            };
            let exact_outs = run_pass(Plan::EXACT, false)?;
            let cand_outs = run_pass(self.plan, true)?;
            let results: Vec<_> = questions
                .iter()
                .zip(exact_outs)
                .zip(cand_outs)
                .map(|((q, ex), ca)| {
                    json!({
                        "question_id": q.question_id,
                        "exact_response": ex,
                        "candidate_response": ca,
                    })
                })
                .collect();
            return Ok(json!({"id": id, "op": "session_prefix", "shared_tokens": lcp, "results": results}));
        }

        let mut session = self.session(max_len + max_tokens + 4, Plan::EXACT)?;
        session.prefill(shared)?;
        let prefix_frontier = session.savepoint()?;
        let mut results = Vec::with_capacity(questions.len());

        for (q, full) in questions.iter().zip(&full_prompts) {
            let suffix = &full[lcp..];
            session.set_plan(Plan::EXACT)?;
            let seed = session.extend_greedy(suffix)?;
            let q_frontier = session.savepoint()?;
            let exact_text = decode_until_eos(&mut session, seed, false)?;
            session.rollback(q_frontier)?;
            session.set_plan(self.plan)?;
            let cand_text = decode_until_eos(&mut session, seed, true)?;
            session.rollback(prefix_frontier)?;
            session.set_plan(Plan::EXACT)?;
            results.push(json!({
                "question_id": q.question_id,
                "exact_response": exact_text,
                "candidate_response": cand_text,
            }));
        }
        session.commit(prefix_frontier)?;
        Ok(json!({"id": id, "op": "session_prefix", "shared_tokens": lcp, "results": results}))
    }

    fn session_batch(
        &self,
        id: &str,
        items: &[SessionBatchItem],
        thinking: bool,
        max_tokens: usize,
    ) -> Result<Value> {
        let chat = self.chat.as_ref().ok_or("session_batch requires a model directory with tokenizer.json")?;
        let max_width = if self.dsv41_wide() { DEEPSEEK_MAX_WIDE_ROWS } else { 4 };
        if !(1..=max_width).contains(&items.len()) {
            return Err(format!("session_batch requires 1 to {max_width} items").into());
        }
        let mut prompt_ids = Vec::with_capacity(items.len());
        for item in items {
            let (_, ids) = chat.prompt(&item.prompt, None, 0, thinking).map_err(|e| e.to_string())?;
            prompt_ids.push(ids);
        }
        if self.dsv41_wide() {
            let mut prompts = Vec::with_capacity(items.len());
            let mut suffixes = Vec::with_capacity(items.len());
            for ids in &prompt_ids {
                if ids.len() < 2 {
                    return Err("wide session_batch prompt is too short".into());
                }
                let (prefix, last) = ids.split_at(ids.len() - 1);
                prompts.push((prefix, probe_context(ids, max_tokens)?));
                suffixes.push(vec![last]);
            }
            let exact = self.wide_responses(&prompts, &suffixes, max_tokens, Plan::EXACT)?;
            let candidate = self.wide_responses(&prompts, &suffixes, max_tokens, self.plan)?;
            let results: Vec<_> = items.iter().zip(exact[0].iter().zip(&candidate[0])).map(|(item, (ex, ca))| {
                json!({"question_id": item.question_id, "exact_response": ex, "candidate_response": ca})
            }).collect();
            return Ok(json!({"id": id, "op": "session_batch", "width": items.len().max(DEEPSEEK_WIDE_ROWS), "results": results}));
        }

        let run_lanes = |sessions: &mut [TextSession<'_>], seeds: &[u32], plan: Plan, candidate: bool| -> Result<Vec<String>> {
            for s in sessions.iter_mut() {
                s.set_plan(plan)?;
            }
            if candidate && self.draft.is_some() {
                let mut lanes: Vec<_> = sessions.iter_mut().zip(seeds).map(|(s, &seed)| (s, seed, self.rows)).collect();
                return self.draft_generate(&mut lanes, max_tokens, &chat.eos_token_ids)?.iter()
                    .map(|ids| chat.tokenizer.decode(ids, true).map_err(|e| e.to_string().into()))
                    .collect();
            }
            let n = sessions.len();
            let mut cur = seeds.to_vec();
            let mut done = vec![false; n];
            let mut out_ids: Vec<Vec<u32>> = vec![Vec::with_capacity(max_tokens); n];
            for i in 0..n {
                if chat.eos_token_ids.contains(&cur[i]) {
                    done[i] = true;
                } else {
                    out_ids[i].push(cur[i]);
                    if max_tokens <= 1 {
                        done[i] = true;
                    }
                }
            }
            while done.iter().any(|&d| !d) {
                let active: Vec<usize> = (0..n).filter(|&i| !done[i]).collect();
                if active.len() == 1 {
                    let idx = active[0];
                    let next = sessions[idx].decode_greedy(cur[idx])?;
                    cur[idx] = next;
                    if chat.eos_token_ids.contains(&next) {
                        done[idx] = true;
                    } else {
                        out_ids[idx].push(next);
                        if out_ids[idx].len() >= max_tokens {
                            done[idx] = true;
                        }
                    }
                } else {
                    // Borrow active sessions mutably in order via split_at_mut
                    let mut pairs: Vec<(&mut TextSession<'_>, u32)> = Vec::with_capacity(active.len());
                    let mut rest: &mut [TextSession<'_>] = &mut *sessions;
                    let mut base = 0;
                    for &idx in &active {
                        let (_, after) = rest.split_at_mut(idx - base);
                        let (head, tail) = after.split_first_mut().expect("active index");
                        pairs.push((head, cur[idx]));
                        rest = tail;
                        base = idx + 1;
                    }
                    let nexts = self.model()?.decode_batch_greedy(&mut pairs)?;
                    for (&idx, next) in active.iter().zip(nexts) {
                        cur[idx] = next;
                        if chat.eos_token_ids.contains(&next) {
                            done[idx] = true;
                        } else {
                            out_ids[idx].push(next);
                            if out_ids[idx].len() >= max_tokens {
                                done[idx] = true;
                            }
                        }
                    }
                }
            }
            out_ids
                .iter()
                .map(|ids| chat.tokenizer.decode(ids, true).map_err(|e| e.to_string().into()))
                .collect()
        };

        let (exact_texts, cand_texts) = if self.prefill_differs() {
            let run_pass = |plan: Plan, candidate: bool| -> Result<Vec<String>> {
                let mut sessions = Vec::with_capacity(prompt_ids.len());
                let mut seeds = Vec::with_capacity(prompt_ids.len());
                for ids in &prompt_ids {
                    let mut session = self.session(ids.len() + max_tokens + 4, plan)?;
                    let seed = session.prefill(ids)?.token_id;
                    sessions.push(session);
                    seeds.push(seed);
                }
                run_lanes(&mut sessions, &seeds, plan, candidate)
            };
            (run_pass(Plan::EXACT, false)?, run_pass(self.plan, true)?)
        } else {
            let mut sessions = Vec::with_capacity(prompt_ids.len());
            let mut seeds = Vec::with_capacity(prompt_ids.len());
            let mut frontiers = Vec::with_capacity(prompt_ids.len());
            for ids in &prompt_ids {
                let mut session = self.session(ids.len() + max_tokens + 4, Plan::EXACT)?;
                let seed = session.prefill(ids)?.token_id;
                let frontier = session.savepoint()?;
                sessions.push(session);
                seeds.push(seed);
                frontiers.push(frontier);
            }
            let exact_texts = run_lanes(&mut sessions, &seeds, Plan::EXACT, false)?;
            for (s, &f) in sessions.iter_mut().zip(&frontiers) {
                s.rollback(f)?;
            }
            let cand_texts = run_lanes(&mut sessions, &seeds, self.plan, true)?;
            for (s, &f) in sessions.iter_mut().zip(&frontiers) {
                s.commit(f)?;
            }
            (exact_texts, cand_texts)
        };
        let results: Vec<_> = items
            .iter()
            .zip(exact_texts)
            .zip(cand_texts)
            .map(|((item, ex), ca)| {
                json!({
                    "question_id": item.question_id,
                    "exact_response": ex,
                    "candidate_response": ca,
                })
            })
            .collect();
        Ok(json!({"id": id, "op": "session_batch", "results": results}))
    }

    fn session_prefix_batch(
        &self,
        id: &str,
        lanes: &[SessionPrefixLane],
        thinking: bool,
        max_tokens: usize,
    ) -> Result<Value> {
        let chat = self.chat.as_ref().ok_or("session_prefix_batch requires tokenizer.json")?;
        let max_width = if self.dsv41_wide() { DEEPSEEK_MAX_WIDE_ROWS } else { 4 };
        if !(1..=max_width).contains(&lanes.len()) || lanes.iter().any(|l| l.questions.is_empty()) {
            return Err(format!("session_prefix_batch requires 1 to {max_width} non-empty prefix lanes").into());
        }
        let n = lanes.len();
        let mut shared_prefixes: Vec<Vec<u32>> = Vec::with_capacity(n);
        let mut lane_max_lens: Vec<usize> = Vec::with_capacity(n);
        let mut suffixes: Vec<Vec<Vec<u32>>> = Vec::with_capacity(n);
        let mut max_rounds = 0;

        for lane in lanes {
            let mut full_prompts = Vec::with_capacity(lane.questions.len());
            let mut max_len = 0;
            for q in &lane.questions {
                let text = format!("{}\n\n{}", lane.prefix, q.question);
                let (_, ids) = chat.prompt(&text, None, 0, thinking).map_err(|e| e.to_string())?;
                max_len = max_len.max(ids.len());
                full_prompts.push(ids);
            }
            let mut lcp = full_prompts[0].len().saturating_sub(1);
            for ids in &full_prompts[1..] {
                let limit = lcp.min(ids.len().saturating_sub(1));
                let mut k = 0;
                while k < limit && full_prompts[0][k] == ids[k] {
                    k += 1;
                }
                lcp = k;
            }
            if lcp == 0 {
                lcp = 1;
            }
            shared_prefixes.push(full_prompts[0][..lcp].to_vec());
            lane_max_lens.push(max_len);
            suffixes.push(full_prompts.iter().map(|ids| ids[lcp..].to_vec()).collect());
            max_rounds = max_rounds.max(lane.questions.len());
        }

        if self.dsv41_wide() {
            let prompts = shared_prefixes.iter().zip(lane_max_lens).map(|(prefix, max_len)| {
                (prefix.as_slice(), max_len + max_tokens + 4)
            }).collect::<Vec<_>>();
            let suffixes: Vec<_> = suffixes.iter().map(|rounds| rounds.iter().map(Vec::as_slice).collect()).collect();
            let exact = self.wide_responses(&prompts, &suffixes, max_tokens, Plan::EXACT)?;
            let candidate = self.wide_responses(&prompts, &suffixes, max_tokens, self.plan)?;
            let mut results = Vec::new();
            for round in 0..max_rounds {
                for (i, lane) in lanes.iter().enumerate() {
                    if let Some(q) = lane.questions.get(round) {
                        results.push(json!({"question_id": q.question_id,
                            "exact_response": exact[round][i], "candidate_response": candidate[round][i]}));
                    }
                }
            }
            return Ok(json!({"id": id, "op": "session_prefix_batch", "width": n.max(DEEPSEEK_WIDE_ROWS), "results": results}));
        }

        let decode_wide = |sessions: &mut [TextSession<'_>], seeds: &[u32], plan: Plan, candidate: bool| -> Result<Vec<String>> {
            for s in sessions.iter_mut() {
                s.set_plan(plan)?;
            }
            if candidate && self.draft.is_some() {
                let mut lanes: Vec<_> = sessions.iter_mut().zip(seeds).map(|(s, &seed)| (s, seed, self.rows)).collect();
                return self.draft_generate(&mut lanes, max_tokens, &chat.eos_token_ids)?.iter()
                    .map(|ids| chat.tokenizer.decode(ids, true).map_err(|e| e.to_string().into()))
                    .collect();
            }
            let mut cur = seeds.to_vec();
            let mut eos_seen = vec![false; n];
            let mut out_ids: Vec<Vec<u32>> = vec![Vec::with_capacity(max_tokens); n];
            for i in 0..n {
                if chat.eos_token_ids.contains(&cur[i]) {
                    eos_seen[i] = true;
                } else {
                    out_ids[i].push(cur[i]);
                }
            }
            // Keep all `n` lanes marching together until every lane has hit EOS or max_tokens,
            // so width-4 kernels (`C_QWEN_WIDE_M4`, `C_FLASH_WIDE_QMV`) stay active on every step!
            let mut steps = 1;
            while steps < max_tokens && eos_seen.iter().any(|&done| !done) {
                if n == 1 {
                    let next = sessions[0].decode_greedy(cur[0])?;
                    cur[0] = next;
                    if chat.eos_token_ids.contains(&next) {
                        eos_seen[0] = true;
                    } else if !eos_seen[0] {
                        out_ids[0].push(next);
                    }
                } else {
                    let mut pairs: Vec<(&mut TextSession<'_>, u32)> =
                        sessions.iter_mut().zip(cur.iter().copied()).collect();
                    let nexts = self.model()?.decode_batch_greedy(&mut pairs)?;
                    for i in 0..n {
                        cur[i] = nexts[i];
                        if !eos_seen[i] {
                            if chat.eos_token_ids.contains(&nexts[i]) {
                                eos_seen[i] = true;
                            } else {
                                out_ids[i].push(nexts[i]);
                            }
                        }
                    }
                }
                steps += 1;
            }
            out_ids
                .iter()
                .map(|ids| chat.tokenizer.decode(ids, true).map_err(|e| e.to_string().into()))
                .collect()
        };

        if self.prefill_differs() {
            let run_pass = |plan: Plan, candidate: bool| -> Result<Vec<Vec<String>>> {
                let mut sessions = Vec::with_capacity(n);
                let mut prefix_frontiers = Vec::with_capacity(n);
                for i in 0..n {
                    let mut session = self.session(lane_max_lens[i] + max_tokens + 4, plan)?;
                    session.prefill(&shared_prefixes[i])?;
                    prefix_frontiers.push(session.savepoint()?);
                    sessions.push(session);
                }
                let mut rounds_out = Vec::with_capacity(max_rounds);
                for round in 0..max_rounds {
                    let mut seeds = Vec::with_capacity(n);
                    for i in 0..n {
                        let q_idx = round % suffixes[i].len();
                        seeds.push(sessions[i].extend_greedy(&suffixes[i][q_idx])?);
                    }
                    rounds_out.push(decode_wide(&mut sessions, &seeds, plan, candidate)?);
                    for i in 0..n {
                        sessions[i].rollback(prefix_frontiers[i])?;
                    }
                }
                for i in 0..n {
                    sessions[i].commit(prefix_frontiers[i])?;
                }
                Ok(rounds_out)
            };
            let exact_rounds = run_pass(Plan::EXACT, false)?;
            let cand_rounds = run_pass(self.plan, true)?;
            let mut results = Vec::new();
            for round in 0..max_rounds {
                for i in 0..n {
                    if round < lanes[i].questions.len() {
                        results.push(json!({
                            "question_id": lanes[i].questions[round].question_id,
                            "exact_response": exact_rounds[round][i],
                            "candidate_response": cand_rounds[round][i],
                        }));
                    }
                }
            }
            return Ok(json!({"id": id, "op": "session_prefix_batch", "results": results}));
        }

        let mut sessions = Vec::with_capacity(n);
        let mut prefix_frontiers = Vec::with_capacity(n);
        for i in 0..n {
            let mut session = self.session(lane_max_lens[i] + max_tokens + 4, Plan::EXACT)?;
            session.prefill(&shared_prefixes[i])?;
            prefix_frontiers.push(session.savepoint()?);
            sessions.push(session);
        }

        let mut results = Vec::new();
        for round in 0..max_rounds {
            let mut seeds = Vec::with_capacity(n);
            let mut q_frontiers = Vec::with_capacity(n);
            for i in 0..n {
                let q_idx = round % suffixes[i].len();
                sessions[i].set_plan(Plan::EXACT)?;
                let seed = sessions[i].extend_greedy(&suffixes[i][q_idx])?;
                let qf = sessions[i].savepoint()?;
                seeds.push(seed);
                q_frontiers.push(qf);
            }
            let exact_texts = decode_wide(&mut sessions, &seeds, Plan::EXACT, false)?;
            for i in 0..n {
                sessions[i].rollback(q_frontiers[i])?;
            }
            let cand_texts = decode_wide(&mut sessions, &seeds, self.plan, true)?;
            for i in 0..n {
                sessions[i].rollback(prefix_frontiers[i])?;
                sessions[i].set_plan(Plan::EXACT)?;
                if round < lanes[i].questions.len() {
                    results.push(json!({
                        "question_id": lanes[i].questions[round].question_id,
                        "exact_response": exact_texts[i],
                        "candidate_response": cand_texts[i],
                    }));
                }
            }
        }
        for i in 0..n {
            sessions[i].commit(prefix_frontiers[i])?;
        }
        Ok(json!({"id": id, "op": "session_prefix_batch", "results": results}))
    }

    fn encode(&self, id: &str, text: &str, raw: bool, thinking: bool, teacher_steps: usize) -> Result<Value> {
        let chat = self.chat.as_ref().ok_or("encode requires tokenizer.json")?;
        let ids = if raw {
            chat.tokenizer.encode(text, false).map_err(|e| e.to_string())?.get_ids().to_vec()
        } else {
            chat.prompt(text, None, 0, thinking).map_err(|e| e.to_string())?.1
        };
        let mut targets = Vec::new();
        let transitions = encode_transitions(teacher_steps, self.draft.is_some().then_some(self.rows))?;
        if transitions > 0 && !ids.is_empty() {
            let ctx = (ids.len() + 2).checked_add(transitions)
                .ok_or("teacher context length exceeds the supported range")?;
            let mut session = self.session(ctx, Plan::EXACT)?;
            let mut tok = session.prefill(&ids)?.token_id;
            targets.push(tok);
            for _ in 0..transitions {
                tok = session.decode_greedy(tok)?;
                targets.push(tok);
            }
        }
        Ok(json!({"id": id, "op": "encode", "ids": ids, "targets": targets}))
    }
}

fn session_model<'a>(session: &TextSession<'a>) -> &'a TextModel {
    session.model()
}

fn plan_catalog() -> Value {
    let plans: BTreeMap<_, _> = Plan::KNOWN.iter().copied()
        .map(|(plan, name)| (name, plan.bits()))
        .chain([("EXACT", Plan::EXACT.bits())])
        .collect();
    json!({
        "masks": {
            "C": Plan::C_MASK.bits(),
            "FAST": Plan::FAST_MASK.bits(),
            "K": Plan::K_MASK.bits(),
            "NAX_VERIFY_PROJECTIONS": Plan::NAX_VERIFY_PROJECTIONS.bits(),
            "W": Plan::W_MASK.bits(),
        },
        "plans": plans,
    })
}

fn run(args: impl IntoIterator<Item = String>) -> Result<()> {
    run_with_io(args, io::stdin().lock(), io::stdout().lock())
}

fn run_with_io(args: impl IntoIterator<Item = String>, input: impl BufRead, mut output: impl Write) -> Result<()> {
    let args: Vec<String> = args.into_iter().collect();
    if args == ["--list-plans"] {
        writeln!(output, "{}", plan_catalog())?;
        return Ok(());
    }
    let mut model = None;
    let mut plan = None;
    let mut draft_path = None;
    let mut quant = DraftQuant::Q4;
    let mut rows = None;
    let mut width_defaults = None;
    let mut sparse_nax = false;
    let mut cache_gib = 4_u64;
    let mut wired_gib: Option<u64> = None;
    let mut iter = args.iter();
    while let Some(flag) = iter.next() {
        match flag.as_str() {
            "--model" => model = iter.next().map(PathBuf::from),
            "--plan" => {
                let value = iter.next().ok_or("--plan requires a value")?;
                plan = Some(if let Some(&(named, _)) = Plan::KNOWN.iter().find(|(_, name)| *name == value.as_str()) {
                    named
                } else if value == "EXACT" {
                    Plan::EXACT
                } else {
                    let bits = match value.strip_prefix("0x") {
                        Some(hex) => u32::from_str_radix(hex, 16)?,
                        None => value.parse()?,
                    };
                    Plan(bits).validate()?
                });
            }
            "--draft-model" => draft_path = Some(PathBuf::from(iter.next().ok_or("--draft-model requires a path")?)),
            "--widths" => {
                let widths = iter.next().ok_or("--widths requires a comma-separated list")?;
                width_defaults = Some(widths.split(',').map(str::parse).collect::<std::result::Result<Vec<_>, _>>()?);
            }
            "--draft-quant" => quant = iter.next().ok_or("--draft-quant requires a value")?.parse()?,
            "--dflash-block-rows" => rows = Some(iter.next().ok_or("--dflash-block-rows requires a value")?.parse()?),
            "--glm-sparse-nax" => sparse_nax = true,
            "--wired-gib" => {
                wired_gib = Some(iter.next().ok_or("--wired-gib requires a value")?.parse()?);
            }
            "--mlx-cache-gib" => cache_gib = iter.next().ok_or("--mlx-cache-gib requires a value")?.parse()?,
            _ => return Err(format!("unknown option {flag}").into()),
        }
    }
    let (Some(model), Some(plan)) = (model, plan) else {
        return Err("usage: vesperforge-lossy-gate --list-plans | --model PATH --plan PLAN".into());
    };
    if plan.contains(Plan::C_QWEN_DFLASH_QMM) && draft_path.is_none() {
        return Err("the DFlash2 QMM plan requires --draft-model".into());
    }
    let draft = if let Some(path) = draft_path {
        let (kind, target) = TextModel::probe_dflash2_target(&model)?;
        if kind != ModelKind::Qwen27 || !plan.allows_single_dflash2(kind) {
            return Err("DFlash2 probes require Qwen27 and a compatible precision plan".into());
        }
        let manifest = dflash2::load_and_validate_manifest(&path, true)?;
        dflash2::check_target_compatibility(&manifest.config, &target)?;
        let qmv = plan.contains(Plan::C_VERIFY_NAX_QMV);
        let rows = *rows.get_or_insert(if qmv { MTP_VERIFY_ROWS } else { manifest.config.block_size });
        if !(2..=8).contains(&rows) || rows > manifest.config.block_size {
            return Err("DFlash2 block rows must be 2 to 8 and fit the draft block size".into());
        }
        if qmv && (quant != DraftQuant::Q4 || rows != MTP_VERIFY_ROWS) {
            return Err("DFlash2 NAX projection requires eight verify rows and a Q4 draft".into());
        }
        Some((manifest, quant, target))
    } else if rows.is_some() {
        return Err("--dflash-block-rows requires --draft-model".into());
    } else {
        None
    };
    let wired_limit = wired_gib.map(|gib| {
        gib.checked_mul(1 << 30).filter(|&bytes| bytes > 0)
            .ok_or("--wired-gib requires a positive number of GiB")
    }).transpose()?;
    let checkpoint = load_policy::Checkpoint::probe(&model);
    let arbiter = vesperforge::governor::WiredLimitArbiter::global();
    let _wired = wired_limit.filter(|_| !checkpoint.manages_wired_budget())
        .map(|requested| arbiter.wired_lease(requested)).transpose()?;
    let wide_verify = plan.contains(Plan::C_DS41_VERIFY_NAX);
    let _deepseek_wired = (wired_limit.is_none() && checkpoint.deepseek41)
        .then(|| {
            if wide_verify {
                let cohorts = if plan.for_prefill().is_exact() { 1 } else { 2 };
                load_policy::configure_deepseek41_wired_with_mtp(&model, DEEPSEEK_MAX_WIDE_ROWS * cohorts, Some(false))
            } else {
                load_policy::configure_deepseek41_wired(&model, 1)
            }
        }).transpose()?;
    let _cache = arbiter.cache_lease(cache_gib << 30)?;
    let chat_opt = chat::Chat::load(&model).ok();
    let mut gate = Gate {
        model_path: model,
        sparse_nax,
        wired_limit,
        model: OnceCell::new(),
        chat: chat_opt,
        plan,
        draft,
        rows: rows.unwrap_or(0),
        verify_steps: Cell::new(0),
        max_verify_rows: Cell::new(0),
    };
    let width_defaults = width_defaults.unwrap_or_else(|| {
        if gate.dsv41_wide() { vec![DEEPSEEK_WIDE_ROWS] } else { default_widths() }
    });
    for line in input.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let row = match serde_json::from_str::<Probe>(&line) {
            Err(error) => json!({"error": format!("probe: {error}")}),
            Ok(probe) => {
                let op = probe.op_name();
                gate.verify_steps.set(0);
                gate.max_verify_rows.set(0);
                let ds41_before = (gate.dsv41_wide() && op != "encode").then(dsv41_verify_nax_hits);
                let started = Instant::now();
                let dflash_sdpa_before = (gate.draft.is_some() && gate.plan.contains(Plan::C_VERIFY_NAX_SDPA))
                    .then(nax_verify_sdpa_calls_by_width);
                let dflash_qmv_before = gate.dflash_qmv().then(|| nax_verify_calls_by_width()[MTP_VERIFY_ROWS]);
                let log_progress = !matches!(probe, Probe::Encode { teacher_steps: 0, .. });
                let (id, result) = match &probe {
                    Probe::Width { id, .. } | Probe::Mtp { id, .. } | Probe::SessionBatch { id, .. }
                    | Probe::SessionPrefixBatch { id, .. } if gate.dflash_qmv() =>
                        (id, Err("DFlash2 NAX projection requires single-session probes".into())),
                    Probe::Rollback { id, prompt_ids, steps } => (id, gate.rollback(id, prompt_ids, *steps)),
                    Probe::Teacher { id, prompt_ids, targets } => (id, gate.teacher(id, prompt_ids, targets)),
                    Probe::Fr256 { id, prompt_ids, steps, probe_every } => {
                        (id, gate.fr256(id, prompt_ids, *steps, *probe_every).map(|mut row| {
                            row["requested_steps"] = json!(steps);
                            row
                        }))
                    }
                    Probe::Width { id, prompt_ids, steps, widths } => {
                        (id, gate.width(id, prompt_ids, *steps, widths.as_deref().unwrap_or(&width_defaults)))
                    }
                    Probe::Mtp { id, prompt_ids, steps, widths } => (id, gate.mtp(id, prompt_ids, *steps, widths)),
                    Probe::Needles { id, prompt_ids, questions } => (id, gate.needles(id, prompt_ids, questions)),
                    Probe::SessionPrefix { id, prefix, questions, thinking, max_tokens } => {
                        (id, gate.session_prefix(id, prefix, questions, *thinking, *max_tokens))
                    }
                    Probe::SessionBatch { id, items, thinking, max_tokens } => {
                        (id, gate.session_batch(id, items, *thinking, *max_tokens))
                    }
                    Probe::SessionPrefixBatch { id, lanes, thinking, max_tokens } => {
                        (id, gate.session_prefix_batch(id, lanes, *thinking, *max_tokens))
                    }
                    Probe::Encode { id, text, raw, thinking, teacher_steps } => {
                        (id, gate.encode(id, text, *raw, *thinking, *teacher_steps))
                    }
                };
                if log_progress {
                    eprintln!("lossy-gate probe {id} wall={:.2}s", started.elapsed().as_secs_f64());
                }
                result.and_then(|mut row| {
                    if let Some(before) = ds41_before {
                        row["dsv41_verify_nax_hits"] = json!(dsv41_verify_nax_hits().wrapping_sub(before));
                        row["max_verify_rows"] = json!(gate.max_verify_rows.get());
                    }
                    if gate.draft.is_some() && !matches!(probe, Probe::Encode { .. }) {
                        let steps = gate.verify_steps.get();
                        if steps == 0 { return Err("probe did not exercise DFlash2 verification".into()); }
                        row["dflash_verify_rows"] = json!(gate.rows);
                        row["dflash_verify_steps"] = json!(steps);
                        if let Some(before) = dflash_qmv_before {
                            let calls = nax_verify_calls_by_width()[MTP_VERIFY_ROWS] - before;
                            if calls < steps {
                                return Err("probe did not exercise the eight-row NAX projection".into());
                            }
                            row["dflash_nax_verify_calls"] = json!(calls);
                        }
                        if let Some(before) = dflash_sdpa_before {
                            let after = nax_verify_sdpa_calls_by_width();
                            let deltas: Vec<_> = after.iter().zip(before).map(|(a, b)| a - b).collect();
                            if gate.dflash_qmv() && deltas[MTP_VERIFY_ROWS] < steps {
                                return Err("probe did not exercise eight-row NAX SDPA on every verify step".into());
                            }
                            row["dflash_nax_sdpa_calls_by_rows"] = json!(deltas);
                        }
                    }
                    Ok(row)
                }).unwrap_or_else(|error| json!({"id": id, "op": op, "error": error.to_string()}))
            }
        };
        writeln!(output, "{row}")?;
        output.flush()?;
    }
    Ok(())
}

fn main() -> ExitCode {
    match run(env::args().skip(1)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("vesperforge-lossy-gate: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
#[path = "../../tests/support/deepseek41.rs"]
#[allow(dead_code)]
mod deepseek_fixture;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_catalog_matches_list_plans_output() {
        assert_eq!(
            include_str!("../../tools/lossy_gate_plans.json"),
            format!("{}\n", plan_catalog()),
            "Regenerate tools/lossy_gate_plans.json with vesperforge-lossy-gate --list-plans",
        );
    }

    #[test]
    fn encode_rounds_teacher_targets_to_complete_dflash_blocks() {
        for (requested, expected) in [(0, 0), (1, 8), (8, 8), (15, 16), (16, 16), (128, 128)] {
            assert_eq!(encode_transitions(requested, None).unwrap(), requested);
            let transitions = encode_transitions(requested, Some(8)).unwrap();
            assert_eq!(transitions, expected);
            if requested > 0 {
                assert_eq!(teacher_transitions(transitions + 1, Some(8)).unwrap(), expected);
            }
        }
        assert!(encode_transitions(usize::MAX, Some(8)).is_err());
    }

    #[test]
    fn dflash_teacher_requires_complete_transition_blocks() {
        for (target_count, transitions) in [(0, 0), (1, 0), (16, 15)] {
            let error = teacher_transitions(target_count, Some(8)).unwrap_err();
            assert_eq!(
                error.to_string(),
                format!("DFlash2 teacher needs a positive multiple of 8 block rows, got {transitions} transitions")
            );
        }
        assert_eq!(teacher_transitions(17, Some(8)).unwrap(), 16);
    }

    #[test]
    fn dflash_qmm_requires_draft_before_model_load() {
        let error = run(["--model", "missing-checkpoint", "--plan", "0x80"].map(String::from)).unwrap_err();
        assert_eq!(error.to_string(), "the DFlash2 QMM plan requires --draft-model");
    }

    #[test]
    fn probes_validate_steps_and_batch_width_before_loading() {
        let mut gate = Gate {
            model_path: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml"),
            sparse_nax: false,
            wired_limit: None,
            model: OnceCell::new(),
            chat: None,
            plan: Plan::EXACT,
            draft: None,
            rows: 0,
            verify_steps: Cell::new(0),
            max_verify_rows: Cell::new(0),
        };
        assert_eq!(gate.rollback("r", &[1], 0).unwrap_err().to_string(), "rollback needs at least one step");
        assert_eq!(gate.width("w", &[1], 0, &[1, 2]).unwrap_err().to_string(), "width needs at least one step");
        assert_eq!(
            gate.width("w", &[1], 1, &[1]).unwrap_err().to_string(),
            "width needs at least one batch width of two or greater"
        );
        let config_error = format!("{}:", gate.model_path.join("config.json").display());
        for widths in [&[1, 2][..], &[2], &[4]] {
            let error = gate.width("w", &[1], 1, widths).unwrap_err();
            assert!(error.to_string().starts_with(config_error.as_str()), "{error}");
        }
        let error = gate.mtp("m", &[1], 2, &[1]).unwrap_err();
        assert!(error.to_string().starts_with(config_error.as_str()), "{error}");
        assert!(gate.model.get().is_none());
    }

    #[test]
    fn width_and_mtp_probe_defaults_preserve_legacy_widths() {
        let width = serde_json::from_str::<Probe>(r#"{"op":"width","id":"w","prompt_ids":[1]}"#).unwrap();
        assert!(matches!(width, Probe::Width { steps: 256, widths: None, .. }));
        assert_eq!(default_widths(), [1, 2]);
        let mtp = serde_json::from_str::<Probe>(r#"{"op":"mtp","id":"m","prompt_ids":[1]}"#).unwrap();
        assert!(matches!(mtp, Probe::Mtp { steps: 64, widths, .. } if widths == [1, 2, 4]));
        assert!(validate_widths(&[1, 2, 3, 4], 4).is_ok());
        for width in [16, 32] {
            assert!(validate_widths(&[1, width], DEEPSEEK_MAX_WIDE_ROWS).is_ok());
        }
        assert!(validate_widths(&[1, 33], DEEPSEEK_MAX_WIDE_ROWS).is_err());
        for bad in [&[][..], &[0], &[5], &[2, 2]] {
            assert!(validate_widths(bad, 4).is_err());
        }
        assert_eq!(first_divergence(&[1, 2], &[1, 2]), None);
        assert_eq!(first_divergence(&[1, 2], &[1, 3]), Some(1));
        assert_eq!(first_divergence(&[1, 2], &[1]), Some(1));
    }

    #[test]
    fn deepseek_mini4_wide_probes_report_real_verify_hits() {
        let (fixture, _) = deepseek_fixture::Fixture::new();
        let has_nax = TextModel::load(&fixture.0).unwrap().has_dsv41_verify_nax();
        let prompt: Vec<u32> = (16..52).collect();
        let targets: Vec<u32> = (60..79).collect();
        let questions = json!([
            {"question_id": "a", "question": "token40 token41"},
            {"question_id": "b", "question": "token42 token43"},
        ]);
        let probes = [
            json!({"id": "e", "op": "encode", "text": "token19", "raw": true}),
            json!({"id": "r", "op": "rollback", "prompt_ids": prompt, "steps": 18}),
            json!({"id": "t", "op": "teacher", "prompt_ids": prompt, "targets": targets}),
            json!({"id": "f", "op": "fr256", "prompt_ids": prompt, "steps": 18}),
            json!({"id": "w", "op": "width", "prompt_ids": prompt, "steps": 2}),
            json!({"id": "n", "op": "needles", "prompt_ids": prompt, "questions": [
                {"ids": [43], "answer": [1]}, {"ids": [44, 45], "answer": [1, 2]},
            ]}),
            json!({"id": "p", "op": "session_prefix", "prefix": "token32 token33",
                "questions": questions, "max_tokens": 18}),
            json!({"id": "b", "op": "session_batch", "items": [
                {"question_id": "a", "prompt": "token34 token35"},
                {"question_id": "b", "prompt": "token36 token37"},
            ], "max_tokens": 18}),
            json!({"id": "pb", "op": "session_prefix_batch", "lanes": [
                {"prefix": "token32 token33", "questions": questions},
                {"prefix": "token36 token37", "questions": [questions[0].clone()]},
            ], "max_tokens": 18}),
        ];
        let input: String = probes.iter().map(|row| format!("{row}\n")).collect();
        let mut output = Vec::new();
        vesperforge::text::reset_dsv41_verify_nax_hits();
        run_with_io(
            ["--model", fixture.0.to_str().unwrap(), "--plan", "C_DS41_VERIFY_NAX", "--widths", "1,32"]
                .map(str::to_owned),
            input.as_bytes(),
            &mut output,
        ).unwrap();
        let receipts: Vec<Value> = output.as_slice().lines()
            .map(|line| serde_json::from_str(&line.unwrap()).unwrap()).collect();
        assert_eq!(receipts.len(), probes.len());
        for (probe, row) in probes.iter().zip(&receipts) {
            println!("wide fixture receipt {row}");
            assert_eq!(row["id"], probe["id"], "{row}");
            assert!(row.get("error").is_none(), "{row}");
            if row["op"] == "encode" {
                assert!(row.get("max_verify_rows").is_none(), "{row}");
                continue;
            }
            let expected_rows = if row["op"] == "width" { DEEPSEEK_MAX_WIDE_ROWS } else { DEEPSEEK_WIDE_ROWS };
            assert_eq!(row["max_verify_rows"], expected_rows, "{row}");
            assert_eq!(row["dsv41_verify_nax_hits"].as_u64().unwrap() > 0, has_nax, "{row}");
        }
        assert_eq!(receipts[1]["bit_mismatches"], 0);
        assert_eq!(receipts[2]["evaluated_transitions"], 18);
        assert_eq!(receipts[3]["steps"].as_array().unwrap().len(), 18);
        assert_eq!(receipts[4]["widths"], json!([1, 32]));
        assert_eq!(receipts[6]["results"].as_array().unwrap().len(), 2);
        assert_eq!(receipts[8]["results"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn deepseek_wide_teacher_scores_the_prefill_seed_for_combined_plans() {
        let (fixture, _) = deepseek_fixture::Fixture::new();
        let plan = (Plan::C_DS41_VERIFY_NAX | Plan::C_DS41_PREFILL).bits().to_string();
        let prompt: Vec<u32> = (16..52).collect();
        let teacher = json!({"id": "t", "op": "teacher", "prompt_ids": prompt, "targets": [60, 61, 62]});
        let fr256 = json!({"id": "f", "op": "fr256", "prompt_ids": prompt, "steps": 2});
        let mut output = Vec::new();
        run_with_io(
            ["--model", fixture.0.to_str().unwrap(), "--plan", &plan].map(str::to_owned),
            format!("{teacher}\n{fr256}\n").as_bytes(),
            &mut output,
        ).unwrap();
        let rows: Vec<Value> = output.as_slice().lines()
            .map(|line| serde_json::from_str(&line.unwrap()).unwrap()).collect();
        let scores = rows[0]["steps"].as_array().unwrap_or_else(|| panic!("{}", rows[0]));
        assert_eq!(scores.len(), 3);
        assert_eq!(scores[0]["depth"], prompt.len() - 1);
        assert_eq!(scores[1]["depth"], prompt.len());
        assert!(scores[0]["stats"]["nll_exact"].as_f64().is_some_and(f64::is_finite));
        assert!(scores[0]["stats"]["nll_cand"].as_f64().is_some_and(f64::is_finite));
        assert_eq!(rows[0]["requested_transitions"], 2);
        assert_eq!(rows[0]["evaluated_transitions"], 2);
        assert_eq!(rows[0]["max_verify_rows"], DEEPSEEK_WIDE_ROWS);
        assert_eq!(rows[1]["steps"].as_array().unwrap_or_else(|| panic!("{}", rows[1])).len(), 2);
    }

    #[test]
    fn rejects_removed_glm_wired_gib_alias() {
        let error = run(
            ["--model", "missing-checkpoint", "--plan", "0", "--glm-wired-gib", "184"].map(String::from),
        )
        .unwrap_err();
        assert_eq!(error.to_string(), "unknown option --glm-wired-gib");
    }
}
