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
    text::{DualStats, MTP_VERIFY_ROWS, SavepointId, TextModel, TextSession,
        dsv41_nax_sparse_prefill_calls, dsv41_trellis_nax_hits, dsv41_trellis_prefill_hits,
        dsv41_verify_nax_hits, nax_verify_qmv_calls_by_width as nax_verify_calls_by_width,
        nax_verify_sdpa_calls_by_width},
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
        session.set_precision_mode(vesperforge::precision::PrecisionMode::Auto);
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

mod fast_gate {
    use super::*;
    use serde::Serialize;
    use std::{
        collections::BTreeSet,
        ffi::CString,
        fs::{self, File},
        io::{BufReader, BufWriter, Read, Seek},
        os::{fd::FromRawFd, unix::ffi::OsStrExt},
        path::Path,
    };
    use vesperforge::{
        dialect::{self, ControlIds, Dialect, DialectKind},
        governor::WiredLimitArbiter,
        moss_lora::hex_sha256,
        precision,
        protocol::StopReason,
        sampling::{SampleParams, reference_sample},
        stream_parser::{ParserConfig, Step, StreamParser},
    };

    const ARMS: [&str; 4] = ["exact", "lower_quant", "one_ulp", "candidate"];
    const NEIGHBORS: [&str; 5] = [
        "short_answer",
        "long_reasoning",
        "code",
        "multilingual",
        "tool_call",
    ];
    const REPLAY_ROUNDS: usize = 20;
    const REPLAY_TOKEN_BUDGET: usize = 4096;
    const PROGRESS_INTERVAL: usize = 25;
    const ALLOWED_PLANS: Plan = Plan::C_DS41_VERIFY_NAX
        .union(Plan::C_DS41_TRELLIS_PREFILL)
        .union(Plan::C_DS41_TRELLIS_NAX)
        .union(Plan::C_DS41_PREFILL);

    fn parse_candidate_plan(raw: &str) -> Result<Plan> {
        let Some(plan) = precision::parse_candidate_plan_override(Some(raw))? else {
            return Err("fast gate requires a nonzero DeepSeek candidate plan".into());
        };
        if plan.is_exact()
            || !plan.without(ALLOWED_PLANS).is_exact()
            || plan.for_decode().is_exact()
        {
            return Err(format!(
                "fast gate batch score capture requires a DeepSeek decode candidate plan, not {raw:?}"
            )
            .into());
        }
        Ok(plan)
    }

    const fn min_width_for_plan(plan: Plan) -> usize {
        if plan.contains(Plan::C_DS41_VERIFY_NAX) {
            DEEPSEEK_WIDE_ROWS
        } else {
            1
        }
    }

    const fn candidate_decode_hits(
        plan: Plan,
        verify_hits: u64,
        trellis_hits: u64,
    ) -> Option<u64> {
        let mut hits = 0;
        if plan.contains(Plan::C_DS41_VERIFY_NAX) {
            if verify_hits == 0 {
                return None;
            }
            hits += verify_hits;
        }
        if plan.contains(Plan::C_DS41_TRELLIS_NAX) {
            if trellis_hits == 0 {
                return None;
            }
            hits += trellis_hits;
        }
        if hits > 0 { Some(hits) } else { None }
    }

    #[derive(Clone, Debug, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
    #[serde(deny_unknown_fields)]
    struct CaseFilter {
        neighbor: String,
        kind: String,
        case_id: String,
    }

    type CaseKey = (String, String, String);

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Request {
        matrix: Matrix,
        suite_json: String,
        #[serde(default)]
        case_filter: Option<Vec<CaseFilter>>,
    }

    #[derive(Deserialize)]
    struct Matrix {
        eligible: bool,
        scope: Scope,
        context_upper_tokens: Option<usize>,
        arms: BTreeMap<String, Command>,
        cells: Vec<MatrixCell>,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Scope {
        schema_version: u32,
        model_id: String,
        quant: String,
        lower_quant: String,
        quant_ladder: Vec<String>,
        candidate_plan: String,
        #[serde(rename = "exact_W")]
        exact_width: usize,
        context_bucket: usize,
        external_draft: bool,
        commit: String,
        suite_sha256: String,
        sampling_seeds: Vec<u64>,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Command {
        argv: Vec<String>,
        environment: BTreeMap<String, Option<String>>,
        precision: String,
        quant: String,
        candidate_plan: Option<String>,
        logit_perturbation_ulp: Option<u8>,
    }

    impl Command {
        fn checkpoint(&self, arm: &str, scope: &Scope) -> Result<PathBuf> {
            let candidate = arm == "candidate";
            let precision = if candidate { "fast" } else { "exact" };
            let quant = if arm == "lower_quant" {
                &scope.lower_quant
            } else {
                &scope.quant
            };
            let plan = candidate.then_some(scope.candidate_plan.as_str());
            if self.precision != precision
                || &self.quant != quant
                || self.candidate_plan.as_deref() != plan
                || self.logit_perturbation_ulp != (arm == "one_ulp").then_some(1)
                || self.environment.len() != 1
                || self
                    .environment
                    .get("VESPERFORGE_CANDIDATE_PLAN")
                    .map(Option::as_deref)
                    != Some(plan)
            {
                return Err(format!("invalid {arm} probe command metadata").into());
            }
            let [
                bin,
                model_flag,
                model,
                precision_flag,
                mode,
                requests_flag,
                requests,
                streams_flag,
                width,
                rest @ ..,
            ] = self.argv.as_slice()
            else {
                return Err(format!("missing arguments in {arm} probe command").into());
            };
            if bin.is_empty()
                || model.is_empty()
                || model.starts_with("--")
                || model_flag != "--model"
                || precision_flag != "--precision"
                || mode != precision
                || requests_flag != "--requests"
                || requests != "-"
                || streams_flag != "--streams"
                || width.parse::<usize>()? != scope.exact_width
            {
                return Err(format!("invalid arguments in {arm} probe command").into());
            }
            match rest {
                [] if !scope.external_draft => Ok(model.into()),
                [flag, draft, quant_flag, quant]
                    if scope.external_draft
                        && flag == "--draft-model"
                        && !draft.is_empty()
                        && !draft.starts_with("--")
                        && quant_flag == "--draft-quant" =>
                {
                    let _: DraftQuant = quant.parse()?;
                    Err(
                        "fast gate cannot capture full-vocabulary external draft verification"
                            .into(),
                    )
                }
                _ => Err(format!("invalid draft arguments in {arm} probe command").into()),
            }
        }
    }

    #[derive(Deserialize)]
    struct MatrixCell {
        neighbor: String,
        neighbor_lanes: usize,
        victim_lanes: usize,
        comparison_case_ids: Vec<String>,
        replay_case_ids: Vec<String>,
        sampling_seeds: Vec<u64>,
        replay_rounds: usize,
        replay_token_budget: usize,
    }

    // Each cell has one frozen prompt and repeating token schedule per neighbor lane.
    // It also maps the collector's case IDs to the corresponding fixtures.
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Suite {
        quant_ladder: Vec<String>,
        // The suite assigns quantization labels to the engine source weight fingerprints.
        source_weight_fingerprints: BTreeMap<String, String>,
        cells: BTreeMap<String, CellFixture>,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct CellFixture {
        comparison_case_ids: Vec<String>,
        replay_case_ids: Vec<String>,
        neighbors: Vec<Neighbor>,
        comparison: BTreeMap<String, Comparison>,
        replay: BTreeMap<String, Replay>,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Neighbor {
        prompt: Option<String>,
        prompt_ids: Option<Vec<u32>>,
        continuation_ids: Vec<u32>,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Comparison {
        prompt: Option<String>,
        prompt_ids: Option<Vec<u32>>,
        reference_answer: Option<String>,
        reference_ids: Option<Vec<u32>>,
        expected_answer: Option<String>,
        rubric: Option<Rubric>,
        context_tokens: usize,
        max_output_tokens: usize,
        temperature: f32,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Rubric {
        accepted_answers: Vec<String>,
        format: AnswerFormat,
    }

    #[derive(Clone, Copy, Deserialize)]
    #[serde(rename_all = "snake_case")]
    enum AnswerFormat {
        Text,
        Json,
    }

    impl AnswerFormat {
        fn matches(self, text: &str) -> bool {
            match self {
                Self::Text => !text.is_empty(),
                Self::Json => serde_json::from_str::<Value>(text).is_ok(),
            }
        }
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Replay {
        prompt: String,
        system: Option<String>,
        tools: Vec<Value>,
        turns: Vec<ExpectedTool>,
        context_tokens: usize,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct ExpectedTool {
        name: String,
        arguments: serde_json::Map<String, Value>,
        result: String,
    }

    fn digest(bytes: &[u8]) -> String {
        hex_sha256(&dialect::sha256(bytes))
    }

    fn exact_choice<T>(text: Option<&str>, ids: Option<&[T]>) -> bool {
        matches!((text, ids), (Some(text), None) if !text.trim().is_empty())
            || matches!((text, ids), (None, Some(ids)) if !ids.is_empty())
    }

    fn matches_ids<T>(ids: &[String], fixtures: &BTreeMap<String, T>) -> bool {
        ids.len() == fixtures.len()
            && ids.iter().all(|id| !id.is_empty())
            && ids
                .iter()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .eq(fixtures.keys())
    }

    impl Request {
        fn validate(&self) -> Result<(Suite, Plan, PathBuf, PathBuf, Option<BTreeSet<CaseKey>>)> {
            let matrix = &self.matrix;
            let scope = &matrix.scope;
            let plan = parse_candidate_plan(&scope.candidate_plan)?;
            let min_width = min_width_for_plan(plan);
            if !matrix.eligible
                || scope.schema_version != 1
                || scope.model_id.trim().is_empty()
                || !matches!(scope.commit.len(), 40 | 64)
                || !scope
                    .commit
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                || !(min_width..=DEEPSEEK_MAX_WIDE_ROWS).contains(&scope.exact_width)
                || scope.sampling_seeds.len() < 2
                || scope.sampling_seeds.len() % 2 != 0
                || scope.sampling_seeds.iter().collect::<BTreeSet<_>>().len()
                    != scope.sampling_seeds.len()
            {
                return Err("invalid fast gate scope or DeepSeek batch width".into());
            }
            let bound = precision::CONTEXT_BUCKETS
                .get(scope.context_bucket)
                .ok_or("invalid context bucket")?;
            if matrix.context_upper_tokens != (*bound != usize::MAX).then_some(*bound)
                || digest(self.suite_json.as_bytes()) != scope.suite_sha256
            {
                return Err("fast gate context bound or suite digest differs from scope".into());
            }
            if matrix.arms.len() != ARMS.len() {
                return Err("fast gate requires exactly four arms".into());
            }
            let path = |arm: &str| -> Result<PathBuf> {
                matrix
                    .arms
                    .get(arm)
                    .ok_or_else(|| format!("missing probe arm {arm}"))?
                    .checkpoint(arm, scope)
            };
            let exact = path("exact")?;
            let lower = path("lower_quant")?;
            if path("candidate")? != exact || path("one_ulp")? != exact || exact == lower {
                return Err(
                    "fast gate arms must share one exact checkpoint and one lower checkpoint"
                        .into(),
                );
            }
            let suite: Suite = serde_json::from_str(&self.suite_json)?;
            if suite.quant_ladder != scope.quant_ladder
                || !suite
                    .quant_ladder
                    .windows(2)
                    .any(|pair| pair[0] == scope.quant && pair[1] == scope.lower_quant)
                || suite
                    .quant_ladder
                    .iter()
                    .any(|level| level.trim().is_empty())
                || suite.quant_ladder.iter().collect::<BTreeSet<_>>().len()
                    != suite.quant_ladder.len()
            {
                return Err("invalid fast gate quantization ladder".into());
            }
            if matrix.cells.len() != NEIGHBORS.len()
                || suite.cells.len() != NEIGHBORS.len()
                || matrix
                    .cells
                    .iter()
                    .map(|cell| cell.neighbor.as_str())
                    .collect::<BTreeSet<_>>()
                    != NEIGHBORS.into_iter().collect()
            {
                return Err("fast gate requires all five neighbor cells".into());
            }
            for cell in &matrix.cells {
                let fixtures = suite
                    .cells
                    .get(&cell.neighbor)
                    .ok_or("missing neighbor fixture cell")?;
                if cell.neighbor_lanes != scope.exact_width - 1
                    || cell.victim_lanes != 1
                    || fixtures.neighbors.len() < cell.neighbor_lanes
                    || cell.sampling_seeds != scope.sampling_seeds
                    || cell.replay_rounds != REPLAY_ROUNDS
                    || cell.replay_token_budget != REPLAY_TOKEN_BUDGET
                    || cell.comparison_case_ids != fixtures.comparison_case_ids
                    || cell.replay_case_ids != fixtures.replay_case_ids
                    || !matches_ids(&cell.comparison_case_ids, &fixtures.comparison)
                    || !matches_ids(&cell.replay_case_ids, &fixtures.replay)
                {
                    return Err(format!("invalid fast gate cell {}", cell.neighbor).into());
                }
                for fixture in &fixtures.neighbors {
                    if !exact_choice(fixture.prompt.as_deref(), fixture.prompt_ids.as_deref())
                        || fixture.continuation_ids.is_empty()
                    {
                        return Err(format!(
                            "invalid neighbor prompt or continuation in {}",
                            cell.neighbor
                        )
                        .into());
                    }
                }
                for (id, fixture) in &fixtures.comparison {
                    if !exact_choice(fixture.prompt.as_deref(), fixture.prompt_ids.as_deref())
                        || !exact_choice(
                            fixture.reference_answer.as_deref(),
                            fixture.reference_ids.as_deref(),
                        )
                        || !matches!((&fixture.expected_answer, &fixture.rubric),
                            (Some(a), None) if !a.trim().is_empty())
                            && !matches!((&fixture.expected_answer, &fixture.rubric),
                                (None, Some(r)) if !r.accepted_answers.is_empty()
                                    && r.accepted_answers.iter().all(|a| r.format.matches(a.trim())))
                        || fixture.max_output_tokens == 0
                        || !fixture.temperature.is_finite()
                        || fixture.temperature <= 0.0
                        || fixture.context_tokens == 0
                    {
                        return Err(
                            format!("invalid comparison fixture {} / {id}", cell.neighbor).into(),
                        );
                    }
                }
                for (id, fixture) in &fixtures.replay {
                    let tools = dialect::canonical_tools(&fixture.tools)?;
                    if fixture.prompt.trim().is_empty()
                        || fixture.turns.len() != REPLAY_ROUNDS
                        || fixture.context_tokens == 0
                        || fixture
                            .turns
                            .iter()
                            .any(|turn| !tools.iter().any(|tool| tool.name == turn.name))
                    {
                        return Err(
                            format!("invalid replay fixture {} / {id}", cell.neighbor).into()
                        );
                    }
                }
            }
            if suite
                .cells
                .values()
                .all(|cell| cell.comparison.is_empty() && cell.replay.is_empty())
            {
                return Err("fast gate suite has no cases".into());
            }
            let selected = match &self.case_filter {
                None => None,
                Some(entries) => {
                    if entries.is_empty() {
                        return Err("fast gate case_filter must not be empty".into());
                    }
                    let mut planned = BTreeSet::new();
                    for cell in &matrix.cells {
                        for id in &cell.comparison_case_ids {
                            planned.insert((
                                cell.neighbor.as_str(),
                                "comparison",
                                id.as_str(),
                            ));
                        }
                        for id in &cell.replay_case_ids {
                            planned.insert((cell.neighbor.as_str(), "replay", id.as_str()));
                        }
                    }
                    let mut filter = BTreeSet::new();
                    for entry in entries {
                        if !planned.contains(&(
                            entry.neighbor.as_str(),
                            entry.kind.as_str(),
                            entry.case_id.as_str(),
                        )) {
                            return Err(format!(
                                "unknown case_filter entry {}/{}/{}",
                                entry.neighbor, entry.kind, entry.case_id
                            )
                            .into());
                        }
                        let key = (
                            entry.neighbor.clone(),
                            entry.kind.clone(),
                            entry.case_id.clone(),
                        );
                        if !filter.insert(key) {
                            return Err(format!(
                                "duplicate case_filter entry {}/{}/{}",
                                entry.neighbor, entry.kind, entry.case_id
                            )
                            .into());
                        }
                    }
                    Some(filter)
                }
            };
            Ok((suite, plan, exact, lower, selected))
        }
    }

    fn request_context(prompt: usize, budget: usize, limit: usize, bucket: usize) -> Result<usize> {
        let context = prompt
            .checked_add(budget)
            .ok_or("request context budget overflows")?;
        let observed_bucket = precision::context_bucket(context);
        if observed_bucket != bucket {
            return Err(format!(
                "request context spans bucket {observed_bucket}, expected {bucket}"
            )
            .into());
        }
        if prompt == 0 || budget == 0 || context > limit {
            return Err("request context exceeds the fixture budget or has an empty input".into());
        }
        Ok(context)
    }

    fn checkpoint_quant<'a>(
        suite: &'a Suite,
        model: &TextModel,
        expected: &str,
    ) -> Result<&'a str> {
        let fingerprint = hex_sha256(
            &model
                .source_weight_fingerprint()
                .ok_or("the loaded checkpoint has no source weight fingerprint")?,
        );
        let mut matches = suite
            .source_weight_fingerprints
            .iter()
            .filter(|(_, hash)| **hash == fingerprint);
        match (matches.next(), matches.next()) {
            (Some((quant, _)), None) if quant == expected => Ok(quant),
            _ => Err(format!("checkpoint weights do not uniquely identify quantization {expected} ({fingerprint})").into()),
        }
    }

    fn chat_tokens(result: chat::CliResult<Vec<u32>>) -> Result<Vec<u32>> {
        result.map_err(|error| error.to_string().into())
    }

    fn prompt_ids(chat: &chat::Chat, text: Option<&str>, ids: Option<&[u32]>) -> Result<Vec<u32>> {
        if let Some(ids) = ids {
            Ok(ids.to_vec())
        } else {
            chat.prompt(text.ok_or("missing prompt")?, None, 0, false)
                .map(|(_, ids)| ids)
                .map_err(|error| error.to_string().into())
        }
    }

    #[derive(Default)]
    struct Perturbation {
        count: usize,
        max_ulp: u32,
    }

    impl Perturbation {
        // Even token IDs move up and odd IDs move down. At a finite endpoint move inward.
        fn apply(&mut self, logits: &mut [f32]) -> Result<()> {
            fn rank(value: f32) -> i64 {
                let magnitude = i64::from(value.to_bits() & 0x7fff_ffff);
                if value.is_sign_negative() {
                    -magnitude
                } else {
                    magnitude
                }
            }

            for (id, value) in logits.iter_mut().enumerate() {
                if !value.is_finite() {
                    return Err("cannot perturb a non-finite exact logit".into());
                }
                let next = if id % 2 == 0 {
                    value.next_up()
                } else {
                    value.next_down()
                };
                let next = if !next.is_finite() {
                    if value.is_sign_positive() {
                        value.next_down()
                    } else {
                        value.next_up()
                    }
                } else {
                    next
                };
                let ulps = rank(next).abs_diff(rank(*value)) as u32;
                self.count += usize::from(ulps != 0);
                self.max_ulp = self.max_ulp.max(ulps);
                *value = next;
            }
            Ok(())
        }
    }

    fn score(exact: &[f32], arm: &[f32], target: u32) -> Result<(f64, f64)> {
        let target = target as usize;
        if exact.len() != arm.len()
            || target >= exact.len()
            || exact.iter().chain(arm).any(|value| !value.is_finite())
        {
            return Err("incompatible or non-finite teacher logits".into());
        }
        let normalize = |values: &[f32]| {
            let max = f64::from(values.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            let sum = values
                .iter()
                .map(|&value| (f64::from(value) - max).exp())
                .sum::<f64>();
            (max, sum.ln())
        };
        let (exact_max, exact_log_sum) = normalize(exact);
        let (arm_max, arm_log_sum) = normalize(arm);
        let exact_prob = |value| (f64::from(value) - exact_max - exact_log_sum).exp();
        let pairs = exact.iter().copied().zip(arm.iter().copied());
        let delta = |p, q| f64::from(q) - f64::from(p);
        let kl = if pairs.clone().all(|(p, q)| delta(p, q).abs() < 0.125) {
            // Center before expm1 to keep sub-FP32 KL visible in the 1-ULP control.
            let mean = pairs
                .clone()
                .map(|(p, q)| exact_prob(p) * delta(p, q))
                .sum::<f64>();
            pairs
                .map(|(p, q)| {
                    let d = delta(p, q) - mean;
                    exact_prob(p) * (d.exp_m1() - d)
                })
                .sum::<f64>()
                .ln_1p()
        } else {
            pairs
                .map(|(p, q)| {
                    let p_log = f64::from(p) - exact_max - exact_log_sum;
                    let q_log = f64::from(q) - arm_max - arm_log_sum;
                    p_log.exp() * (p_log - q_log)
                })
                .sum()
        };
        if !kl.is_finite() || kl < -1e-6 {
            return Err("invalid host teacher KL".into());
        }
        let nll = arm_max - f64::from(arm[target]) + arm_log_sum;
        Ok((kl.max(0.0), nll))
    }

    struct Evidence<'a> {
        quant: &'a str,
        width: usize,
        context_bucket: usize,
        external_draft: bool,
        candidate_plan: Option<&'a str>,
        coverage: Coverage,
        perturbation: Option<Perturbation>,
    }

    #[derive(Default)]
    struct Coverage {
        hits: u64,
        fallback: bool,
    }

    impl Coverage {
        fn observe(&mut self, hits: u64) {
            self.hits += hits;
            self.fallback |= hits == 0;
        }

        fn merge(&mut self, other: Self) {
            self.hits += other.hits;
            self.fallback |= other.fallback;
        }
    }

    impl Evidence<'_> {
        fn fields(&self) -> Result<Value> {
            let applied_plan = if self.candidate_plan.is_some() {
                self.candidate_plan.filter(|_| self.coverage.hits > 0)
            } else {
                Some("EXACT")
            };
            let mut fields = json!({
                "observed_W": self.width,
                "observed_quant": self.quant,
                "observed_context_bucket": self.context_bucket,
                "observed_external_draft": self.external_draft,
                "applied_plan": applied_plan,
            });
            if self.candidate_plan.is_some() {
                fields["coverage_hits"] = json!(self.coverage.hits);
                fields["stock_fallback"] = json!(self.coverage.fallback || self.coverage.hits == 0);
            }
            if let Some(ulp) = &self.perturbation {
                if ulp.count == 0 || ulp.max_ulp != 1 {
                    return Err(
                        "the one-ULP arm needs a nonzero count of exactly one-ULP changes".into(),
                    );
                }
                fields["ulp_perturbations"] = json!(ulp.count);
                fields["max_perturbation_ulp"] = json!(ulp.max_ulp);
            }
            Ok(fields)
        }

        fn row(&self, data: Value) -> Result<Value> {
            let mut row = self.fields()?;
            row.as_object_mut()
                .unwrap()
                .extend(data.as_object().unwrap().clone());
            Ok(row)
        }
    }

    struct NeighborTokens {
        prompt: Vec<u32>,
        continuation: Vec<u32>,
    }

    #[derive(Clone, Copy)]
    struct Arm<'a> {
        gate: &'a Gate,
        quant: &'a str,
        candidate_plan: Option<&'a str>,
        plan: Plan,
        one_ulp: bool,
    }

    impl Arm<'_> {
        fn plan(&self) -> Result<Plan> {
            let model = self.gate.model()?;
            Ok(if self.candidate_plan.is_some() {
                self.plan
                    .admit_dsv41_verify_nax(model.kind(), model.has_dsv41_verify_nax())
            } else {
                Plan::EXACT
            })
        }

        fn evidence(&self, context_bucket: usize) -> Result<Evidence<'_>> {
            Ok(Evidence {
                quant: self.quant,
                width: 1,
                context_bucket,
                external_draft: self.gate.model()?.dflash2_loaded(),
                candidate_plan: self.candidate_plan,
                coverage: Coverage::default(),
                perturbation: self.one_ulp.then(Perturbation::default),
            })
        }
    }

    fn check_prefill_leaks(plan: Plan, trellis_prefill_hits: u64, sparse_prefill_hits: u64) -> Result<()> {
        if !plan.contains(Plan::C_DS41_TRELLIS_PREFILL) && trellis_prefill_hits != 0 {
            return Err("prefill unexpectedly launched trellis NAX".into());
        }
        if !plan.contains(Plan::C_DS41_PREFILL) && sparse_prefill_hits != 0 {
            return Err("prefill unexpectedly launched sparse NAX".into());
        }
        Ok(())
    }

    fn check_decode_leaks(plan: Plan, verify_hits: u64, trellis_hits: u64) -> Result<()> {
        if !plan.contains(Plan::C_DS41_VERIFY_NAX) && verify_hits != 0 {
            return Err("decode unexpectedly launched verify NAX".into());
        }
        if !plan.intersects(Plan::C_DS41_VERIFY_NAX | Plan::C_DS41_TRELLIS_NAX) && trellis_hits != 0
        {
            return Err("decode unexpectedly launched trellis NAX".into());
        }
        Ok(())
    }

    fn prefill<'a>(
        arm: &Arm<'a>,
        prompt: &[u32],
        context: usize,
    ) -> Result<(TextSession<'a>, Vec<f32>, bool)> {
        let plan = arm.plan()?;
        let mut session = arm.gate.session(context, plan)?;
        let prior_trellis_prefill = dsv41_trellis_prefill_hits();
        let prior_sparse_prefill = dsv41_nax_sparse_prefill_calls();
        let logits = session.prefill(prompt)?.logits;
        let trellis_prefill_hits = dsv41_trellis_prefill_hits().wrapping_sub(prior_trellis_prefill);
        let sparse_prefill_hits =
            dsv41_nax_sparse_prefill_calls().wrapping_sub(prior_sparse_prefill);
        check_prefill_leaks(plan, trellis_prefill_hits, sparse_prefill_hits)?;
        let prefill_ok = if arm.candidate_plan.is_some() {
            (!arm.plan.contains(Plan::C_DS41_TRELLIS_PREFILL)
                || prompt.len() < 5
                || trellis_prefill_hits > 0)
                && (!arm.plan.contains(Plan::C_DS41_PREFILL)
                    || prompt.len() < 16
                    || sparse_prefill_hits > 0)
        } else {
            true
        };
        Ok((session, logits, prefill_ok))
    }

    struct NeighborPool<'a, 't> {
        tokens: &'t [NeighborTokens],
        prefill_plan: Plan,
        sessions: Vec<TextSession<'a>>,
        marks: Vec<SavepointId>,
        budget: usize,
        warmed_steps: usize,
        #[cfg(test)]
        prefills: usize,
    }

    impl<'a, 't> NeighborPool<'a, 't> {
        fn new(
            gate: &'a Gate,
            tokens: &'t [NeighborTokens],
            prefill_plan: Plan,
            budget: usize,
        ) -> Result<Self> {
            let prefill_plan = prefill_plan.for_prefill();
            let mut sessions = Vec::with_capacity(tokens.len());
            let mut marks = Vec::with_capacity(tokens.len());
            for lane in tokens {
                let context = lane
                    .prompt
                    .len()
                    .checked_add(budget)
                    .ok_or("neighbor context budget overflows")?;
                let mut session = gate.session(context, prefill_plan)?;
                let prior_trellis_prefill = dsv41_trellis_prefill_hits();
                let prior_sparse_prefill = dsv41_nax_sparse_prefill_calls();
                session.prefill(&lane.prompt)?;
                check_prefill_leaks(
                    prefill_plan,
                    dsv41_trellis_prefill_hits().wrapping_sub(prior_trellis_prefill),
                    dsv41_nax_sparse_prefill_calls().wrapping_sub(prior_sparse_prefill),
                )?;
                let mark = session.savepoint()?;
                sessions.push(session);
                marks.push(mark);
            }
            Ok(Self {
                tokens,
                prefill_plan,
                sessions,
                marks,
                budget,
                warmed_steps: 0,
                #[cfg(test)]
                prefills: tokens.len(),
            })
        }

        fn restore(&mut self, plan: Plan) -> Result<()> {
            if plan.for_prefill() != self.prefill_plan {
                return Err("neighbor pool prefill plan mismatch".into());
            }
            for (session, &mark) in self.sessions.iter_mut().zip(&self.marks) {
                session.rollback(mark)?;
                // Sampling and arm switches change the decode plan outside the session transaction.
                session.set_plan(plan)?;
            }
            Ok(())
        }

        fn prepare(&mut self, plan: Plan, neighbor_budget: usize) -> Result<()> {
            if neighbor_budget > self.budget {
                return Err("neighbor budget exceeds the prepared neighbor pool".into());
            }
            self.restore(plan)
        }
    }

    struct LazyNeighborPool<'a, 't> {
        gate: &'a Gate,
        tokens: &'t [NeighborTokens],
        budget: usize,
        pools: Vec<NeighborPool<'a, 't>>,
    }

    impl<'a, 't> LazyNeighborPool<'a, 't> {
        fn new(gate: &'a Gate, tokens: &'t [NeighborTokens], budget: usize) -> Self {
            Self {
                gate,
                tokens,
                budget,
                pools: Vec::new(),
            }
        }

        fn tokens(&self) -> &'t [NeighborTokens] {
            self.tokens
        }

        fn get_or_init(&mut self, plan: Plan) -> Result<&mut NeighborPool<'a, 't>> {
            let key = plan.for_prefill();
            if let Some(index) = self.pools.iter().position(|pool| pool.prefill_plan == key) {
                return Ok(&mut self.pools[index]);
            }
            self.pools
                .push(NeighborPool::new(self.gate, self.tokens, key, self.budget)?);
            Ok(self.pools.last_mut().unwrap())
        }
    }

    struct Batch<'a, 'b, 't> {
        arm: Arm<'a>,
        victim: TextSession<'a>,
        pool: &'b mut NeighborPool<'a, 't>,
        tick: usize,
    }

    struct DecodeTick {
        token: u32,
        width: usize,
        hits: u64,
    }

    impl<'a, 'b, 't> Batch<'a, 'b, 't> {
        fn new(
            arm: &Arm<'a>,
            pool: &'b mut NeighborPool<'a, 't>,
            prompt: &[u32],
            context: usize,
            neighbor_budget: usize,
        ) -> Result<(Self, Vec<f32>, bool)> {
            pool.prepare(arm.plan()?, neighbor_budget)?;
            let (victim, logits, prefill_ok) = prefill(arm, prompt, context)?;
            Ok((
                Self {
                    arm: *arm,
                    victim,
                    pool,
                    tick: 0,
                },
                logits,
                prefill_ok,
            ))
        }

        fn savepoint(&mut self) -> Result<SavepointId> {
            Ok(self.victim.savepoint()?)
        }

        fn restore(&mut self, victim_mark: SavepointId) -> Result<()> {
            let plan = self.arm.plan()?;
            self.victim.rollback(victim_mark)?;
            // Sampling changes the decode plan outside the session transaction.
            self.victim.set_plan(plan)?;
            self.pool.restore(plan)?;
            self.tick = 0;
            Ok(())
        }

        fn decode(
            &mut self,
            token: u32,
            capture: Option<i32>,
            sampling: &SamplingSpec,
        ) -> Result<DecodeTick> {
            let inputs = std::iter::once(token).chain(
                self.pool
                    .tokens
                    .iter()
                    .map(|lane| lane.continuation[self.tick % lane.continuation.len()]),
            );
            let mut lanes: Vec<_> = std::iter::once(&mut self.victim)
                .chain(self.pool.sessions.iter_mut())
                .zip(inputs)
                .collect();
            let width = lanes.len();
            let prior_verify = dsv41_verify_nax_hits();
            let prior_trellis = dsv41_trellis_nax_hits();
            let token = if sampling.is_greedy_unconstrained() {
                self.arm.gate.batch_decode(&mut lanes, None, capture)?[0]
            } else {
                let greedy = SamplingSpec::default();
                let reads: Vec<_> = std::iter::once((sampling, None))
                    .chain(std::iter::repeat_n((&greedy, None), width - 1))
                    .collect();
                self.arm
                    .gate
                    .model()?
                    .decode_sampled_batch(&mut lanes, &reads)?
                    .into_iter()
                    .collect::<std::result::Result<Vec<_>, _>>()?[0]
            };
            let active_plan = if sampling.is_greedy_unconstrained() {
                self.arm.plan()?
            } else {
                Plan::EXACT
            };
            let verify_hits = dsv41_verify_nax_hits().wrapping_sub(prior_verify);
            let trellis_hits = dsv41_trellis_nax_hits().wrapping_sub(prior_trellis);
            check_decode_leaks(active_plan, verify_hits, trellis_hits)?;
            let hits = candidate_decode_hits(self.arm.plan, verify_hits, trellis_hits).unwrap_or(0);
            self.tick += 1;
            Ok(DecodeTick { token, width, hits })
        }
    }

    #[cfg(test)]
    fn peek_exact(session: &mut TextSession<'_>, token: u32) -> Result<Vec<f32>> {
        // Read the row-exact victim scores before committing this input to the batch.
        let mark = session.savepoint()?;
        let readout = session.decode(token)?;
        session.rollback(mark)?;
        session.commit(mark)?;
        Ok(readout.logits)
    }

    fn encode_neighbors(chat: &chat::Chat, fixtures: &[Neighbor]) -> Result<Vec<NeighborTokens>> {
        fixtures
            .iter()
            .map(|fixture| {
                Ok(NeighborTokens {
                    prompt: prompt_ids(
                        chat,
                        fixture.prompt.as_deref(),
                        fixture.prompt_ids.as_deref(),
                    )?,
                    continuation: fixture.continuation_ids.clone(),
                })
            })
            .collect()
    }

    // This file has one FP32 row per reference token in matrix order. Unlink it
    // immediately so errors, interruption and process exit cannot leave logits behind.
    fn reference_spool() -> Result<File> {
        let pattern = env::temp_dir().join("vesperforge-fast-gate-XXXXXX");
        let mut name = CString::new(pattern.as_os_str().as_bytes())?.into_bytes_with_nul();
        // mkstemp replaces the six trailing Xs and opens the new file with mode 0600.
        let fd = unsafe { libc::mkstemp(name.as_mut_ptr().cast()) };
        if fd < 0 {
            return Err(io::Error::last_os_error().into());
        }
        let file = unsafe { File::from_raw_fd(fd) };
        if unsafe { libc::unlink(name.as_ptr().cast()) } != 0 {
            return Err(io::Error::last_os_error().into());
        }
        #[cfg(target_os = "macos")]
        if unsafe { libc::fcntl(fd, libc::F_NOCACHE, 1) } != 0 {
            return Err(io::Error::last_os_error().into());
        }
        Ok(file)
    }

    fn write_reference(spool: &mut impl Write, bytes: &mut Vec<u8>, logits: &[f32]) -> Result<()> {
        bytes.clear();
        bytes.extend(logits.iter().flat_map(|logit| logit.to_le_bytes()));
        spool.write_all(bytes)?;
        Ok(())
    }

    #[derive(Default)]
    struct Totals {
        kl: f64,
        nll: f64,
    }

    impl Totals {
        fn add(&mut self, (kl, nll): (f64, f64)) {
            self.kl += kl;
            self.nll += nll;
        }
    }

    struct ComparisonWork<'a> {
        fixture: &'a Comparison,
        prompt: Vec<u32>,
        targets: Vec<u32>,
        context: usize,
    }

    impl<'a> ComparisonWork<'a> {
        fn new(fixture: &'a Comparison, chat: &chat::Chat, bucket: usize) -> Result<Self> {
            let prompt = prompt_ids(
                chat,
                fixture.prompt.as_deref(),
                fixture.prompt_ids.as_deref(),
            )?;
            let targets = match &fixture.reference_ids {
                Some(ids) => ids.clone(),
                None => chat_tokens(
                    chat.encode_dialect_text(fixture.reference_answer.as_deref().unwrap()),
                )?,
            };
            if targets.len() < 2 {
                return Err(
                    "comparison needs a target scored by candidate decode after prefill".into(),
                );
            }
            if targets.len() > fixture.max_output_tokens {
                return Err(
                    "comparison reference answer exceeds the requested output budget".into(),
                );
            }
            let context = request_context(
                prompt.len(),
                fixture.max_output_tokens,
                fixture.context_tokens,
                bucket,
            )?;
            Ok(Self {
                fixture,
                prompt,
                targets,
                context,
            })
        }

        fn validate(&self, model: &TextModel, neighbors: &[NeighborTokens]) -> Result<()> {
            validate_work(
                model,
                self.context,
                &self.prompt,
                self.fixture.max_output_tokens,
                neighbors,
            )?;
            if self
                .targets
                .iter()
                .any(|&id| id as usize >= model.vocab_size())
            {
                return Err("out-of-vocabulary reference answer".into());
            }
            Ok(())
        }
    }

    fn exact_teacher<'a>(
        exact: &Arm<'a>,
        candidate: &Arm<'a>,
        work: &ComparisonWork<'_>,
        pool: &mut NeighborPool<'a, '_>,
        perturbation: &mut Perturbation,
        coverage: &mut Coverage,
        spool: &mut impl Write,
    ) -> Result<[Totals; 3]> {
        let (mut exact, exact_seed, _) = prefill(exact, &work.prompt, work.context)?;
        let (mut candidate, candidate_seed, prefill_ok) = Batch::new(
            candidate,
            pool,
            &work.prompt,
            work.context,
            work.fixture.max_output_tokens,
        )?;
        if !prefill_ok {
            coverage.fallback = true;
            return Err("candidate prefill did not exercise requested NAX plan".into());
        }
        let mut totals: [Totals; 3] = std::array::from_fn(|_| Totals::default());
        let mut bytes = Vec::new();
        let mut reference = |logits: &[f32], target| -> Result<()> {
            write_reference(spool, &mut bytes, logits)?;
            totals[0].add(score(logits, logits, target)?);
            let mut perturbed = logits.to_vec();
            perturbation.apply(&mut perturbed)?;
            totals[1].add(score(logits, &perturbed, target)?);
            Ok(())
        };

        let first = work.targets[0];
        let mut candidate_total = Totals::default();
        candidate_total.add(score(&exact_seed, &candidate_seed, first)?);
        reference(&exact_seed, first)?;
        let greedy = SamplingSpec::default();
        for pair in work.targets.windows(2) {
            let (token, target) = (pair[0], pair[1]);
            let prior_verify = dsv41_verify_nax_hits();
            let prior_trellis = dsv41_trellis_nax_hits();
            let exact_out = exact.decode_capture(token, 0)?;
            check_decode_leaks(
                Plan::EXACT,
                dsv41_verify_nax_hits().wrapping_sub(prior_verify),
                dsv41_trellis_nax_hits().wrapping_sub(prior_trellis),
            )?;
            reference(&exact_out.logits, target)?;
            let tick = candidate.decode(token, Some(1), &greedy)?;
            coverage.observe(tick.hits);
            let stats =
                TextSession::compare_captured(&mut exact, &mut candidate.victim, Some(target))?;
            if stats.finite == 0
                || !stats.kl_full.is_finite()
                || stats.kl_full < -1e-6
                || !stats.nll_cand.is_finite()
                || stats.nll_cand < 0.0
            {
                return Err("invalid device teacher comparison".into());
            }
            candidate_total.add((f64::from(stats.kl_full.max(0.0)), f64::from(stats.nll_cand)));
        }
        if coverage.hits == 0 {
            return Err("no reference token was scored by candidate verify NAX".into());
        }
        totals[2] = candidate_total;
        Ok(totals)
    }

    fn lower_teacher(
        arm: &Arm<'_>,
        work: &ComparisonWork<'_>,
        spool: &mut impl Read,
    ) -> Result<Totals> {
        let mut lower = arm.gate.session(work.context, Plan::EXACT)?;
        let mut logits = lower.prefill(&work.prompt)?.logits;
        let mut bytes = vec![
            0;
            logits
                .len()
                .checked_mul(4)
                .ok_or("reference logit row size overflows")?
        ];
        let mut exact = vec![0.0; logits.len()];
        let mut totals = Totals::default();
        for (index, &target) in work.targets.iter().enumerate() {
            if index != 0 {
                logits = lower.decode(work.targets[index - 1])?.logits;
            }
            spool.read_exact(&mut bytes)?;
            for (logit, bytes) in exact.iter_mut().zip(bytes.chunks_exact(4)) {
                *logit = f32::from_le_bytes(bytes.try_into().unwrap());
            }
            totals.add(score(&exact, &logits, target)?);
        }
        Ok(totals)
    }

    fn timed_decode<'a>(
        arm: &Arm<'a>,
        work: &ComparisonWork<'_>,
        pool: &mut NeighborPool<'a, '_>,
    ) -> Result<(f64, usize, Coverage)> {
        let greedy = SamplingSpec::default();
        let inputs = &work.targets[..work.targets.len() - 1];
        // Pre-grow pooled neighbor global KV slabs with a throwaway victim so
        // every arm starts the timed decode with an identical fresh victim.
        if inputs.len() > pool.warmed_steps {
            let (mut warmup_batch, _, _) = Batch::new(
                arm,
                pool,
                &work.prompt,
                work.context,
                work.fixture.max_output_tokens,
            )?;
            for &token in inputs {
                warmup_batch.decode(token, None, &greedy)?;
            }
            warmup_batch.pool.restore(arm.plan()?)?;
            warmup_batch.pool.warmed_steps = inputs.len();
        }
        let (mut batch, _, prefill_ok) = Batch::new(
            arm,
            pool,
            &work.prompt,
            work.context,
            work.fixture.max_output_tokens,
        )?;
        let victim_mark = batch.savepoint()?;
        // Take a nested step savepoint on each pooled neighbor so warmup detaches
        // COW pages and step rollback keeps them detached across the timed loop.
        let neighbor_marks = batch
            .pool
            .sessions
            .iter_mut()
            .map(|session| Ok(session.savepoint()?))
            .collect::<Result<Vec<_>>>()?;
        batch.decode(inputs[0], None, &greedy)?;
        batch.victim.rollback(victim_mark)?;
        batch.victim.commit(victim_mark)?;
        for (session, mark) in batch.pool.sessions.iter_mut().zip(neighbor_marks) {
            session.rollback(mark)?;
            session.commit(mark)?;
        }
        batch.tick = 0;
        let expected_plan = arm.plan()?;
        if batch.victim.savepoint_depth() != 0
            || batch
                .pool
                .sessions
                .iter()
                .zip(batch.pool.tokens)
                .any(|(session, lane)| {
                    session.savepoint_depth() != 1
                        || session.consumed() != lane.prompt.len()
                        || session.plan() != expected_plan
                })
        {
            return Err("timed decode warmup left unexpected session state".into());
        }
        let arbiter = WiredLimitArbiter::global();
        arbiter.sync_before_unload()?;
        let mut coverage = Coverage {
            hits: 0,
            fallback: !prefill_ok,
        };
        let mut width = 1;
        let begin = Instant::now();
        for &token in inputs {
            let tick = batch.decode(token, None, &greedy)?;
            width = tick.width;
            coverage.observe(tick.hits);
        }
        arbiter.sync_before_unload()?;
        let speed = inputs.len() as f64 / begin.elapsed().as_secs_f64();
        if !speed.is_finite() || speed <= 0.0 {
            return Err("invalid comparison time".into());
        }
        Ok((speed, width, coverage))
    }

    struct Generation {
        ids: Vec<u32>,
        stop: StopReason,
        coverage: Coverage,
    }

    fn draw(
        logits: &mut [f32],
        sampling: &SamplingSpec,
        pos: usize,
        evidence: &mut Evidence<'_>,
    ) -> Result<u32> {
        if let Some(perturbation) = &mut evidence.perturbation {
            perturbation.apply(logits)?;
        }
        Ok(reference_sample(
            logits,
            &SampleParams::new(sampling, pos as u64),
            None,
            None,
        )?)
    }

    impl Batch<'_, '_, '_> {
        fn generate(
            &mut self,
            mut logits: Vec<f32>,
            limit: usize,
            sampling: &SamplingSpec,
            eos: &[u32],
            evidence: &mut Evidence<'_>,
            mut stop_after: impl FnMut(u32) -> Result<bool>,
        ) -> Result<Generation> {
            if limit == 0 || limit > self.victim.context_left() {
                return Err("generation budget exceeds the prepared victim context".into());
            }
            let mut ids = Vec::new();
            let mut coverage = Coverage::default();
            if !sampling.is_greedy_unconstrained() {
                self.victim
                    .set_plan(self.victim.plan().for_sampled_decode())?;
                for session in &mut self.pool.sessions {
                    session.set_plan(session.plan().for_sampled_decode())?;
                }
            }
            let mut token = draw(&mut logits, sampling, self.victim.consumed(), evidence)?;
            let stop = loop {
                ids.push(token);
                if eos.contains(&token) {
                    break StopReason::EndTurn;
                }
                if stop_after(token)? {
                    break StopReason::ToolCalls;
                }
                if ids.len() == limit {
                    break StopReason::MaxOutputTokens;
                }
                if evidence.perturbation.is_some() {
                    if self.pool.sessions.is_empty() {
                        let prior_verify = dsv41_verify_nax_hits();
                        let prior_trellis = dsv41_trellis_nax_hits();
                        let mut logits = self.victim.decode(token)?.logits;
                        check_decode_leaks(
                            Plan::EXACT,
                            dsv41_verify_nax_hits().wrapping_sub(prior_verify),
                            dsv41_trellis_nax_hits().wrapping_sub(prior_trellis),
                        )?;
                        evidence.width = evidence.width.max(1);
                        if sampling.is_greedy_unconstrained() {
                            coverage.observe(0);
                        }
                        self.tick += 1;
                        token = draw(&mut logits, sampling, self.victim.consumed(), evidence)?;
                    } else {
                        // Advance the full W-wide exact batch and capture lane 0 logits in one pass.
                        let next = self.decode(token, Some(0), &SamplingSpec::default())?;
                        let mut logits = self.victim.take_captured_logits(0)?;
                        evidence.width = evidence.width.max(next.width);
                        if sampling.is_greedy_unconstrained() {
                            coverage.observe(next.hits);
                        }
                        token = draw(&mut logits, sampling, self.victim.consumed(), evidence)?;
                    }
                } else {
                    let next = self.decode(token, None, sampling)?;
                    evidence.width = evidence.width.max(next.width);
                    if sampling.is_greedy_unconstrained() {
                        coverage.observe(next.hits);
                    }
                    token = next.token;
                }
            };
            Ok(Generation {
                ids,
                stop,
                coverage,
            })
        }
    }

    fn validate_work(
        model: &TextModel,
        context: usize,
        prompt: &[u32],
        neighbor_budget: usize,
        neighbors: &[NeighborTokens],
    ) -> Result<()> {
        let valid_ids = |ids: &[u32]| {
            !ids.is_empty() && ids.iter().all(|&id| (id as usize) < model.vocab_size())
        };
        if context > model.max_context()
            || !valid_ids(prompt)
            || neighbors.iter().any(|lane| {
                !valid_ids(&lane.prompt)
                    || !valid_ids(&lane.continuation)
                    || lane
                        .prompt
                        .len()
                        .checked_add(neighbor_budget)
                        .is_none_or(|size| size > model.max_context())
            })
        {
            return Err(
                "fixture tokens or context budget are outside the checkpoint limits".into(),
            );
        }
        Ok(())
    }

    fn grade(fixture: &Comparison, text: &str) -> (bool, bool) {
        let text = text.trim();
        match &fixture.rubric {
            Some(rubric) => (
                rubric
                    .accepted_answers
                    .iter()
                    .any(|answer| answer.trim() == text),
                rubric.format.matches(text),
            ),
            None => (
                fixture.expected_answer.as_ref().unwrap().trim() == text,
                AnswerFormat::Text.matches(text),
            ),
        }
    }

    fn comparison_observation<'a>(
        arm: &Arm<'a>,
        work: &ComparisonWork<'_>,
        chat: &chat::Chat,
        pool: &mut NeighborPool<'a, '_>,
        seeds: &[u64],
        mut evidence: Evidence<'_>,
        totals: Totals,
        reused_speed: Option<f64>,
    ) -> Result<Value> {
        // Keep timed decode on its own fresh victim without capture or retained victim savepoints.
        let (speed, width, timing) = match reused_speed {
            Some(speed) => (speed, pool.tokens.len() + 1, Coverage::default()),
            None => timed_decode(arm, work, pool)?,
        };
        evidence.width = width;
        let budget = work.fixture.max_output_tokens;
        let (mut batch, logits, prefill_ok) =
            Batch::new(arm, pool, &work.prompt, work.context, budget)?;
        evidence.coverage.fallback |= !prefill_ok;
        let victim_mark = batch.savepoint()?;
        let generate = |batch: &mut Batch<'_, '_, '_>,
                        sampling: &SamplingSpec,
                        evidence: &mut Evidence<'_>|
         -> Result<(bool, bool)> {
            let generation = batch.generate(
                logits.clone(),
                budget,
                sampling,
                chat.eos_ids(),
                evidence,
                |_| Ok(false),
            )?;
            // Generation can fall back independently of teacher scoring and timing.
            // Only the teacher contributes to the reported coverage hit count.
            evidence.coverage.fallback |= generation.coverage.fallback;
            let end = generation.ids.len() - usize::from(generation.stop == StopReason::EndTurn);
            let text = chat
                .tokenizer
                .decode(&generation.ids[..end], true)
                .map_err(|error| error.to_string())?;
            Ok(grade(work.fixture, &text))
        };
        let (task_correct, format_ok) =
            generate(&mut batch, &SamplingSpec::default(), &mut evidence)?;
        let sampled = seeds
            .iter()
            .map(|&seed| {
                batch.restore(victim_mark)?;
                let spec = SamplingSpec {
                    seed,
                    temperature: work.fixture.temperature,
                    ..SamplingSpec::default()
                };
                let (correct, format) = generate(&mut batch, &spec, &mut evidence)?;
                Ok(match (correct, format) {
                    (_, false) => "bad_format",
                    (false, true) => "wrong",
                    (true, true) => "correct",
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let tokens = work.targets.len() as f64;
        if !totals.kl.is_finite() || !totals.nll.is_finite() {
            return Err("invalid comparison score".into());
        }
        let mut row = evidence.row(json!({
            "kl": totals.kl / tokens, "nll": totals.nll / tokens, "speed": speed,
            "task_correct": task_correct, "format_ok": format_ok, "sampled": sampled,
        }))?;
        if arm.candidate_plan.is_some() {
            row["speed_coverage_hits"] = json!(timing.hits);
            row["speed_stock_fallback"] = json!(timing.fallback);
            row["stock_fallback"] = json!(evidence.coverage.fallback || timing.fallback);
        }
        Ok(row)
    }

    #[derive(Serialize)]
    struct Turn {
        parsed: bool,
        args_match: bool,
    }

    #[derive(Serialize)]
    struct ReplayResult {
        tokens: usize,
        terminated: bool,
        turns: Vec<Turn>,
    }

    fn play_replay(
        fixture: &Replay,
        dialect: &Dialect,
        bucket: usize,
        render: impl Fn(&[Value]) -> Result<Vec<u32>>,
        mut generate: impl FnMut(
            &[u32],
            usize,
            usize,
            &mut dyn FnMut(u32, &[u8]) -> Step,
        ) -> Result<Generation>,
    ) -> Result<ReplayResult> {
        let tools = dialect::canonical_tools(&fixture.tools)?;
        let dsml_token = dialect.ids.deepseek41.as_ref().and_then(|ids| ids.dsml);
        let mut messages = Vec::new();
        if let Some(system) = &fixture.system {
            messages.push(json!({"role": "system", "content": system}));
        }
        messages.push(json!({"role": "user", "content": fixture.prompt}));
        let mut result = ReplayResult {
            tokens: 0,
            terminated: false,
            turns: Vec::with_capacity(REPLAY_ROUNDS),
        };
        // The final turn sees the twentieth tool result and must end without another call.
        for expected in fixture.turns.iter().map(Some).chain(std::iter::once(None)) {
            let budget = REPLAY_TOKEN_BUDGET - result.tokens;
            if budget == 0 {
                break;
            }
            let prompt = render(&messages)?;
            let context = request_context(prompt.len(), budget, fixture.context_tokens, bucket)?;
            let mut parser = StreamParser::new(ParserConfig {
                dialect: dialect.clone(),
                tools: tools.clone(),
                starts_in_reasoning: false,
                reasoning_prefix: Vec::new(),
                parallel_tool_calls: false,
                tools_enabled: true,
                call_id_prefix: format!("call_{}", result.turns.len()),
            });
            let mut terminal_bytes = Vec::new();
            let generation = generate(&prompt, context, budget, &mut |id, bytes| {
                let bytes = if bytes.is_empty() && dsml_token == Some(id) {
                    "｜DSML｜".as_bytes()
                } else {
                    bytes
                };
                if expected.is_none() {
                    terminal_bytes.extend_from_slice(bytes);
                }
                parser.push(id, bytes)
            })?;
            if generation.ids.is_empty() || generation.ids.len() > budget {
                return Err("replay generated an invalid token count".into());
            }
            result.tokens += generation.ids.len();
            let eos = generation
                .ids
                .last()
                .copied()
                .filter(|id| dialect.ids.stop.contains(id));
            if let Some(id) = eos {
                // The parser rejects a stop control inside an open DSML envelope,
                // including one with no invocation or text between its opener and EOS.
                parser.push(id, &[]);
            }
            let outcome = parser.finish(eos, generation.stop);
            let Some(expected) = expected else {
                // A closed empty calls envelope has no tool calls or parser errors.
                let has_envelope = ["<｜DSML｜ calls>", "</｜DSML｜ calls>"]
                    .iter()
                    .any(|marker| {
                        terminal_bytes
                            .windows(marker.len())
                            .any(|bytes| bytes == marker.as_bytes())
                    });
                result.terminated = !has_envelope
                    && generation.stop == StopReason::EndTurn
                    && eos.is_some()
                    && outcome.tool_calls.is_empty()
                    && outcome.errors.is_empty();
                break;
            };
            let call = outcome.tool_calls.first();
            let parsed = outcome.tool_calls.len() == 1 && outcome.errors.is_empty();
            let args_match = parsed
                && call.is_some_and(|call| {
                    call.name == expected.name
                        && serde_json::from_str::<serde_json::Map<String, Value>>(
                            &call.arguments_json,
                        )
                        .is_ok_and(|arguments| arguments == expected.arguments)
                });
            result.turns.push(Turn { parsed, args_match });
            if !args_match {
                break;
            }
            let call = call.unwrap();
            messages.push(json!({
                "role": "assistant", "content": outcome.content, "reasoning_content": outcome.reasoning,
                "tool_calls": [{
                    "id": call.call_id, "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments_json},
                }],
            }));
            messages.push(
                json!({"role": "tool", "tool_call_id": call.call_id, "content": expected.result}),
            );
        }
        Ok(result)
    }

    fn replay<'a>(
        fixture: &Replay,
        arm: &Arm<'a>,
        chat: &chat::Chat,
        pool: &mut LazyNeighborPool<'a, '_>,
        bucket: usize,
    ) -> Result<Value> {
        let kind = DialectKind::DeepSeek41;
        let ids = ControlIds::resolve(
            kind,
            |token| chat.tokenizer.token_to_id(token),
            chat.eos_ids(),
        )?;
        let dialect = Dialect::new(kind, ids)?;
        let render = |messages: &[Value]| {
            let prompt = chat::render_deepseek41(
                messages,
                Some(&fixture.tools),
                Some(false),
                None,
                true,
                true,
            )
            .map_err(|error| error.to_string())?;
            chat_tokens(chat.encode_deepseek41_prompt(&prompt))
        };
        let mut victim = None::<TextSession<'_>>;
        let mut tick = 0usize;
        let mut evidence = arm.evidence(bucket)?;
        let greedy = SamplingSpec::default();
        let result = play_replay(
            fixture,
            &dialect,
            bucket,
            render,
            |prompt, context, budget, feed| {
                validate_work(
                    arm.gate.model()?,
                    context,
                    prompt,
                    REPLAY_TOKEN_BUDGET,
                    pool.tokens(),
                )?;
                let initialized = victim.take().is_some();
                let arm_plan = arm.plan()?;
                let pool = pool.get_or_init(arm_plan)?;
                if !initialized {
                    pool.prepare(arm_plan, REPLAY_TOKEN_BUDGET)?;
                    tick = 0;
                }
                let (session, logits, prefill_ok) = prefill(arm, prompt, context)?;
                evidence.coverage.fallback |= !prefill_ok;
                let mut batch = Batch {
                    arm: *arm,
                    victim: session,
                    pool,
                    tick,
                };
                evidence.context_bucket = precision::context_bucket(context);
                let mut generation = batch.generate(
                    logits,
                    budget,
                    &greedy,
                    chat.eos_ids(),
                    &mut evidence,
                    |id| {
                        let bytes = chat.tokenizer.raw_token_bytes(id).unwrap_or_default();
                        Ok(feed(id, &bytes) == Step::StopAfterFirstCall)
                    },
                )?;
                tick = batch.tick;
                victim = Some(batch.victim);
                evidence
                    .coverage
                    .merge(std::mem::take(&mut generation.coverage));
                Ok(generation)
            },
        )?;
        evidence.row(serde_json::to_value(result)?)
    }

    fn record(
        neighbor: &str,
        id: &str,
        arms: [Value; 4],
        reference_tokens: Option<usize>,
    ) -> Value {
        let arms = ARMS.into_iter().zip(arms).collect::<BTreeMap<_, _>>();
        let kind = if reference_tokens.is_some() {
            "comparison"
        } else {
            "replay"
        };
        let mut row = json!({"kind": kind, "neighbor": neighbor, "case_id": id, "arms": arms});
        if let Some(tokens) = reference_tokens {
            row["reference_tokens"] = json!(tokens);
        }
        row
    }

    fn load(path: PathBuf, width: usize, plan: Plan) -> Result<Gate> {
        let model = TextModel::load_deepseek41_with_mtp(&path, width, None, Some(false))?;
        Ok(Gate {
            model_path: path,
            sparse_nax: false,
            wired_limit: None,
            model: OnceCell::from(model),
            chat: None,
            plan,
            draft: None,
            rows: 0,
            verify_steps: Cell::new(0),
            max_verify_rows: Cell::new(0),
        })
    }

    fn with_checkpoint<T>(
        path: PathBuf,
        width: usize,
        plan: Plan,
        resident_sessions: usize,
        observe: impl FnOnce(&Gate) -> Result<T>,
    ) -> Result<T> {
        let arbiter = WiredLimitArbiter::global();
        let mut wired = load_policy::configure_deepseek41_wired_with_mtp(
            &path,
            resident_sessions,
            Some(false),
        )?;
        let mut cache = arbiter.cache_lease(4 << 30)?;
        let gate = load(path, width, plan)?;
        let result = observe(&gate);
        let drained = arbiter.sync_before_unload();
        drop(gate);
        // Retiring the wired lease fences GPU work and clears cached allocations.
        let cache_released = cache.finish();
        let wired_released = wired.finish();
        drained?;
        cache_released?;
        wired_released?;
        result
    }

    fn shared_chat(exact: &Path, lower: &Path) -> Result<chat::Chat> {
        fn read_json(path: &Path) -> Result<Option<Value>> {
            match File::open(path) {
                Ok(file) => Ok(Some(serde_json::from_reader(BufReader::new(file))?)),
                Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
                Err(error) => Err(error.into()),
            }
        }

        fn hf_tokenizer_json(path: &Path) -> Result<Option<Value>> {
            match read_json(&path.join("tokenizer.json"))? {
                Some(json) => Ok(Some(json)),
                None => read_json(&path.join("tokenizer-compat/tokenizer.json")),
            }
        }

        for metadata in ["tokenizer_config.json", "generation_config.json"] {
            if read_json(&exact.join(metadata))? != read_json(&lower.join(metadata))? {
                return Err(format!("the checkpoints use different {metadata}").into());
            }
        }
        let chat = chat::Chat::load(exact).map_err(|error| error.to_string())?;
        let lower_chat = chat::Chat::load(lower).map_err(|error| error.to_string())?;
        let vocab_matches = match (&chat.tokenizer, &lower_chat.tokenizer) {
            (
                chat::ChatTokenizer::Hf(exact_tokenizer),
                chat::ChatTokenizer::Hf(lower_tokenizer),
            ) => {
                let exact_json =
                    hf_tokenizer_json(exact)?.ok_or("missing exact HF tokenizer.json")?;
                let lower_json =
                    hf_tokenizer_json(lower)?.ok_or("missing lower HF tokenizer.json")?;
                if exact_json != lower_json {
                    return Err(
                        "the checkpoints use different HF tokenizer.json configurations".into(),
                    );
                }
                exact_tokenizer.get_vocab(true) == lower_tokenizer.get_vocab(true)
            }
            (chat::ChatTokenizer::Tiktoken(_), chat::ChatTokenizer::Tiktoken(_)) => {
                fs::read(exact.join("tiktoken.model"))? == fs::read(lower.join("tiktoken.model"))?
            }
            _ => false,
        };
        if !vocab_matches || chat.eos_ids() != lower_chat.eos_ids() {
            return Err("checkpoint tokenizer vocabularies or stop tokens differ".into());
        }
        Ok(chat)
    }

    enum Case<'a> {
        Comparison(&'a Comparison),
        Replay(&'a Replay),
    }

    fn cell_neighbor_budget(
        cell: &MatrixCell,
        fixtures: &CellFixture,
        neighbors: &[NeighborTokens],
        max_context: usize,
    ) -> usize {
        let fits = |budget: usize| {
            neighbors.iter().all(|lane| {
                lane.prompt
                    .len()
                    .checked_add(budget)
                    .is_some_and(|size| size <= max_context)
            })
        };
        let mut max_budget = 0usize;
        for id in &cell.comparison_case_ids {
            let budget = fixtures.comparison[id].max_output_tokens;
            if fits(budget) {
                max_budget = max_budget.max(budget);
            }
        }
        if !cell.replay_case_ids.is_empty() && fits(REPLAY_TOKEN_BUDGET) {
            max_budget = max_budget.max(REPLAY_TOKEN_BUDGET);
        }
        max_budget
    }

    fn for_cases<'a>(
        gate: &'a Gate,
        matrix: &Matrix,
        suite: &Suite,
        chat: &chat::Chat,
        filter: Option<&BTreeSet<CaseKey>>,
        mut observe: impl FnMut(&str, &str, &mut LazyNeighborPool<'a, '_>, Case<'_>) -> Result<()>,
    ) -> Result<()> {
        let max_context = gate.model()?.max_context();
        let selected = |neighbor: &str, kind: &str, id: &str| {
            filter.is_none_or(|keys| {
                keys.contains(&(neighbor.to_owned(), kind.to_owned(), id.to_owned()))
            })
        };
        for cell in &matrix.cells {
            let fixtures = &suite.cells[&cell.neighbor];
            let neighbors = encode_neighbors(chat, &fixtures.neighbors[..cell.neighbor_lanes])?;
            let budget = cell_neighbor_budget(cell, fixtures, &neighbors, max_context);
            let mut pool = LazyNeighborPool::new(gate, &neighbors, budget);
            for id in &cell.comparison_case_ids {
                if !selected(&cell.neighbor, "comparison", id) {
                    continue;
                }
                observe(
                    &cell.neighbor,
                    id,
                    &mut pool,
                    Case::Comparison(&fixtures.comparison[id]),
                )
                .map_err(|error| format!("comparison {} / {id}: {error}", cell.neighbor))?;
            }
            for id in &cell.replay_case_ids {
                if !selected(&cell.neighbor, "replay", id) {
                    continue;
                }
                observe(
                    &cell.neighbor,
                    id,
                    &mut pool,
                    Case::Replay(&fixtures.replay[id]),
                )
                .map_err(|error| format!("replay {} / {id}: {error}", cell.neighbor))?;
            }
        }
        Ok(())
    }

    fn log_phase_progress(
        phase: &str,
        event: &str,
        done: usize,
        total: usize,
        case_id: Option<(&str, &str)>,
        started: Instant,
    ) {
        let wall = started.elapsed().as_secs_f64();
        match case_id {
            Some((neighbor, id)) => eprintln!(
                "fast-gate progress: phase={phase} done={done}/{total} case={neighbor}/{id} wall={wall:.1}s"
            ),
            None => eprintln!(
                "fast-gate progress: phase={phase} event={event} done={done}/{total} wall={wall:.1}s"
            ),
        }
    }

    pub(super) fn run(input: impl BufRead, mut output: impl Write) -> Result<()> {
        let request: Request = serde_json::from_reader(input)?;
        let (suite, candidate_plan, exact_path, lower_path, case_filter) = request.validate()?;
        let matrix = &request.matrix;
        let scope = &matrix.scope;
        let bucket = scope.context_bucket;
        let chat = shared_chat(&exact_path, &lower_path)?;
        let mut spool = reference_spool()?;
        let mut rows = Vec::new();
        let total_cases: usize = match &case_filter {
            Some(filter) => filter.len(),
            None => matrix
                .cells
                .iter()
                .map(|cell| cell.comparison_case_ids.len() + cell.replay_case_ids.len())
                .sum(),
        };
        let started = Instant::now();

        let width = scope.exact_width;
        let resident_sessions = if !candidate_plan.for_prefill().is_exact() && width > 1 {
            2 * width
        } else {
            width + 1
        };
        log_phase_progress("exact+one_ulp+candidate", "start", 0, total_cases, None, started);
        // Teacher scoring needs one exact victim alongside the candidate batch.
        let exact_vocab =
            with_checkpoint(exact_path, width, candidate_plan, resident_sessions, |gate| {
                let model = gate.model()?;
                let quant = checkpoint_quant(&suite, model, &scope.quant)?;
                let exact = Arm {
                    gate,
                    quant,
                    candidate_plan: None,
                    plan: Plan::EXACT,
                    one_ulp: false,
                };
                let one_ulp = Arm {
                    one_ulp: true,
                    ..exact
                };
                let candidate = Arm {
                    candidate_plan: Some(&scope.candidate_plan),
                    plan: candidate_plan,
                    ..exact
                };
                let mut reference = BufWriter::new(&mut spool);
                let mut exact_done = 0usize;
                for_cases(
                    gate,
                    matrix,
                    &suite,
                    &chat,
                    case_filter.as_ref(),
                    |neighbor, id, pool, case| {
                        let row = match case {
                            Case::Comparison(fixture) => {
                                let work = ComparisonWork::new(fixture, &chat, bucket)?;
                                work.validate(model, pool.tokens())?;
                                let observed_bucket = precision::context_bucket(work.context);
                                let exact_evidence = exact.evidence(observed_bucket)?;
                                let mut ulp_evidence = one_ulp.evidence(observed_bucket)?;
                                let mut candidate_evidence = candidate.evidence(observed_bucket)?;
                                let candidate_pool = pool.get_or_init(candidate.plan()?)?;
                                let [e, u, c] = exact_teacher(
                                    &exact,
                                    &candidate,
                                    &work,
                                    candidate_pool,
                                    ulp_evidence.perturbation.as_mut().unwrap(),
                                    &mut candidate_evidence.coverage,
                                    &mut reference,
                                )?;
                                let candidate_row = comparison_observation(
                                    &candidate,
                                    &work,
                                    &chat,
                                    candidate_pool,
                                    &scope.sampling_seeds,
                                    candidate_evidence,
                                    c,
                                    None,
                                )?;
                                let exact_pool = pool.get_or_init(Plan::EXACT)?;
                                let exact_row = comparison_observation(
                                    &exact,
                                    &work,
                                    &chat,
                                    exact_pool,
                                    &scope.sampling_seeds,
                                    exact_evidence,
                                    e,
                                    None,
                                )?;
                                let exact_speed = exact_row["speed"]
                                    .as_f64()
                                    .ok_or("missing exact arm speed")?;
                                let ulp_row = comparison_observation(
                                    &one_ulp,
                                    &work,
                                    &chat,
                                    exact_pool,
                                    &scope.sampling_seeds,
                                    ulp_evidence,
                                    u,
                                    Some(exact_speed),
                                )?;
                                record(
                                    neighbor,
                                    id,
                                    [exact_row, Value::Null, ulp_row, candidate_row],
                                    Some(work.targets.len()),
                                )
                            }
                            Case::Replay(fixture) => {
                                let mut observe = |arm| replay(fixture, arm, &chat, pool, bucket);
                                record(
                                    neighbor,
                                    id,
                                    [
                                        observe(&exact)?,
                                        Value::Null,
                                        observe(&one_ulp)?,
                                        observe(&candidate)?,
                                    ],
                                    None,
                                )
                            }
                        };
                        rows.push(row);
                        exact_done += 1;
                        if exact_done.is_multiple_of(PROGRESS_INTERVAL) {
                            log_phase_progress(
                                "exact+one_ulp+candidate",
                                "case",
                                exact_done,
                                total_cases,
                                Some((neighbor, id)),
                                started,
                            );
                        }
                        Ok(())
                    },
                )?;
                reference.flush()?;
                Ok(model.vocab_size())
            })?;
        log_phase_progress(
            "exact+one_ulp+candidate",
            "end",
            rows.len(),
            total_cases,
            None,
            started,
        );

        spool.rewind()?;
        log_phase_progress("lower_quant", "start", 0, total_cases, None, started);
        with_checkpoint(lower_path, width, Plan::EXACT, width, |gate| {
            let model = gate.model()?;
            let quant = checkpoint_quant(&suite, model, &scope.lower_quant)?;
            if model.vocab_size() != exact_vocab {
                return Err("checkpoint model vocabularies differ".into());
            }
            let lower = Arm {
                gate,
                quant,
                candidate_plan: None,
                plan: Plan::EXACT,
                one_ulp: false,
            };
            let mut reference = BufReader::new(&mut spool);
            let mut receipts = rows.iter_mut();
            let mut lower_done = 0usize;
            for_cases(
                gate,
                matrix,
                &suite,
                &chat,
                case_filter.as_ref(),
                |neighbor, id, pool, case| {
                    let row = receipts.next().ok_or("missing phase A observation")?;
                    row["arms"]["lower_quant"] = match case {
                        Case::Comparison(fixture) => {
                            let work = ComparisonWork::new(fixture, &chat, bucket)?;
                            work.validate(model, pool.tokens())?;
                            let evidence = lower.evidence(precision::context_bucket(work.context))?;
                            let totals = lower_teacher(&lower, &work, &mut reference)?;
                            let pool = pool.get_or_init(Plan::EXACT)?;
                            comparison_observation(
                                &lower,
                                &work,
                                &chat,
                                pool,
                                &scope.sampling_seeds,
                                evidence,
                                totals,
                                None,
                            )?
                        }
                        Case::Replay(fixture) => replay(fixture, &lower, &chat, pool, bucket)?,
                    };
                    lower_done += 1;
                    if lower_done.is_multiple_of(PROGRESS_INTERVAL) {
                        log_phase_progress(
                            "lower_quant",
                            "case",
                            lower_done,
                            total_cases,
                            Some((neighbor, id)),
                            started,
                        );
                    }
                    Ok(())
                },
            )?;
            if !reference.fill_buf()?.is_empty() || receipts.next().is_some() {
                return Err("unpaired phase A observations".into());
            }
            Ok(())
        })?;
        log_phase_progress("lower_quant", "end", rows.len(), total_cases, None, started);
        for row in rows {
            writeln!(output, "{row}")?;
        }
        output.flush()?;
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn envelope_with(plan: &str, width: usize) -> Value {
            let neighbor_lanes = width - 1;
            let mut cells = BTreeMap::new();
            let mut matrix_cells = Vec::new();
            for neighbor in NEIGHBORS {
                let comparison = if neighbor == "short_answer" {
                    json!({"answer": {"prompt_ids": (16..52).collect::<Vec<_>>(), "reference_ids": [60, 61],
                        "expected_answer": "token24", "context_tokens": 256,
                        "max_output_tokens": 2, "temperature": 0.8}})
                } else {
                    json!({})
                };
                let ids: Vec<_> = comparison.as_object().unwrap().keys().collect();
                matrix_cells.push(json!({
                    "neighbor": neighbor, "neighbor_lanes": neighbor_lanes, "victim_lanes": 1,
                    "comparison_case_ids": ids, "replay_case_ids": [], "sampling_seeds": [7, 8],
                    "replay_rounds": 20, "replay_token_budget": 4096,
                    "comparison_cases_min": 299, "replays_min": 1,
                }));
                cells.insert(neighbor, json!({
                    "comparison_case_ids": ids, "replay_case_ids": [], "comparison": comparison,
                    "replay": {}, "neighbors": vec![json!({"prompt_ids": [30, 31], "continuation_ids": [32, 33]}); neighbor_lanes],
                }));
            }
            let suite = json!({
                "quant_ladder": ["q6", "q4"], "source_weight_fingerprints": {}, "cells": cells,
            })
            .to_string();
            let mut arms = BTreeMap::new();
            for arm in ARMS {
                let candidate = (arm == "candidate").then_some(plan);
                let lower = arm == "lower_quant";
                let precision = if candidate.is_some() { "fast" } else { "exact" };
                let mut command = json!({
                    "argv": ["vesperforge", "--model", if lower { "lower" } else { "exact" },
                        "--precision", precision, "--requests", "-", "--streams", width.to_string()],
                    "environment": {"VESPERFORGE_CANDIDATE_PLAN": candidate},
                    "quant": if lower { "q4" } else { "q6" }, "precision": precision,
                });
                if let Some(candidate) = candidate {
                    command["candidate_plan"] = json!(candidate);
                }
                if arm == "one_ulp" {
                    command["logit_perturbation_ulp"] = json!(1);
                }
                arms.insert(arm, command);
            }
            json!({
                "suite_json": suite,
                "matrix": {
                    "eligible": true, "context_upper_tokens": 8192, "arms": arms, "cells": matrix_cells,
                    "scope": {
                        "schema_version": 1, "model_id": "example", "quant": "q6", "lower_quant": "q4",
                        "quant_ladder": ["q6", "q4"], "candidate_plan": plan,
                        "exact_W": width, "context_bucket": 0, "external_draft": false, "commit": "1".repeat(40),
                        "suite_sha256": digest(suite.as_bytes()), "sampling_seeds": [7, 8],
                    },
                },
            })
        }

        fn envelope() -> Value {
            envelope_with("C_DS41_VERIFY_NAX", 16)
        }

        #[test]
        fn collector_cli_accepts_only_one_flag_and_validates_matrix() {
            let mut input = envelope();
            let request: Request = serde_json::from_value(input.clone()).unwrap();
            let (_, plan, exact, lower, filter) = request.validate().unwrap();
            assert_eq!(plan, Plan::C_DS41_VERIFY_NAX);
            assert_eq!(exact, Path::new("exact"));
            assert_eq!(lower, Path::new("lower"));
            assert!(filter.is_none());

            let error = run_with_io(
                ["--fast-gate-v1", "--model"].map(str::to_owned),
                &b""[..],
                io::sink(),
            )
            .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("usage: vesperforge-lossy-gate --fast-gate-v1")
            );

            input["matrix"]["arms"]["exact"]["argv"]
                .as_array_mut()
                .unwrap()
                .pop();
            let error = run_with_io(
                ["--fast-gate-v1".to_owned()],
                input.to_string().as_bytes(),
                io::sink(),
            )
            .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("missing arguments in exact probe command")
            );

            let input = envelope().to_string() + "{}";
            assert!(
                run_with_io(["--fast-gate-v1".to_owned()], input.as_bytes(), io::sink()).is_err()
            );
        }

        #[test]
        fn perturbation_changes_every_finite_logit_by_one_ulp() {
            let original = [
                0.0,
                -0.0,
                -1.0,
                1.0,
                f32::MAX,
                -f32::MAX,
                -f32::from_bits(1),
                f32::from_bits(1),
            ];
            let expected = [
                f32::from_bits(1),
                -f32::from_bits(1),
                (-1.0_f32).next_up(),
                1.0_f32.next_down(),
                f32::MAX.next_down(),
                (-f32::MAX).next_up(),
                -0.0,
                0.0,
            ];
            let mut actual = original;
            let mut stats = Perturbation::default();
            stats.apply(&mut actual).unwrap();
            assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
            assert_eq!(stats.count, original.len());
            assert_eq!(stats.max_ulp, 1);
            assert!(stats.apply(&mut [f32::NAN]).is_err());
        }

        #[test]
        fn teacher_scores_full_vocabulary_in_nats() {
            let log_three = 3.0_f32.ln();
            let exact = [0.0, 0.0];
            let (kl, nll) = score(&exact, &[0.0, log_three], 1).unwrap();
            assert!((kl - 0.5 * (4.0_f64 / 3.0).ln()).abs() < 1e-8);
            assert!((nll - (4.0_f64 / 3.0).ln()).abs() < 1e-8);
            assert_eq!(score(&exact, &exact, 0).unwrap(), (0.0, 2.0_f64.ln()));
            let original = [1.0, 1.0];
            let mut perturbed = original;
            Perturbation::default().apply(&mut perturbed).unwrap();
            let (kl, _) = score(&original, &perturbed, 0).unwrap();
            let delta = f64::from(perturbed[0]) - f64::from(perturbed[1]);
            assert!((kl - delta.powi(2) / 8.0).abs() < 1e-22);
            assert!(score(&exact, &[0.0], 0).is_err());
            assert!(score(&exact, &exact, 2).is_err());
        }

        #[test]
        fn comparison_prefill_savepoints_match_fresh_greedy_and_eight_samples() {
            let (primary, _) = super::super::deepseek_fixture::Fixture::new();
            let lower = super::super::deepseek_fixture::Fixture::with_affine_dense(64);
            let width = 16;
            let budget = 12;
            let neighbors: Vec<_> = (1..width)
                .map(|lane| NeighborTokens {
                    prompt: (16..32 + lane as u32).collect(),
                    continuation: vec![32 + lane as u32, 49, 53, 61, 72],
                })
                .collect();
            let greedy = SamplingSpec::default();
            let samples = (7..15).map(|seed| SamplingSpec {
                seed,
                temperature: 0.8,
                ..SamplingSpec::default()
            });
            let specs: Vec<_> = std::iter::once(greedy.clone()).chain(samples).collect();
            for name in ARMS {
                let checkpoint = if name == "lower_quant" {
                    &lower
                } else {
                    &primary
                };
                let gate = load(checkpoint.0.clone(), width, Plan::C_DS41_VERIFY_NAX).unwrap();
                let arm = Arm {
                    gate: &gate,
                    quant: if name == "lower_quant" { "q4" } else { "q6" },
                    one_ulp: name == "one_ulp",
                    candidate_plan: (name == "candidate").then_some("C_DS41_VERIFY_NAX"),
                    plan: if name == "candidate" {
                        Plan::C_DS41_VERIFY_NAX
                    } else {
                        Plan::EXACT
                    },
                };
                for prompt in [(16..52).collect::<Vec<_>>(), (50..91).collect()] {
                    let context = prompt.len() + budget;
                    let run = |batch: &mut Batch<'_, '_, '_>, logits, sampling| {
                        let mut evidence = arm.evidence(0).unwrap();
                        let outcome = batch
                            .generate(logits, budget, sampling, &[], &mut evidence, |_| Ok(false))
                            .unwrap();
                        (outcome, evidence)
                    };
                    let expected: Vec<_> = specs
                        .iter()
                        .chain([&greedy])
                        .map(|sampling| {
                            let mut fresh_pool =
                                NeighborPool::new(arm.gate, &neighbors, Plan::EXACT, budget)
                                    .unwrap();
                            let (mut fresh, logits, _) =
                                Batch::new(&arm, &mut fresh_pool, &prompt, context, budget)
                                    .unwrap();
                            let outcome = run(&mut fresh, logits.clone(), sampling);
                            (logits, outcome)
                        })
                        .collect();
                    let mut pool =
                        NeighborPool::new(arm.gate, &neighbors, Plan::EXACT, budget).unwrap();
                    let (mut batch, logits, _) =
                        Batch::new(&arm, &mut pool, &prompt, context, budget).unwrap();
                    let victim_mark = batch.savepoint().unwrap();
                    for (trial, (sampling, (cold_logits, (cold, mut cold_evidence)))) in
                        specs.iter().chain([&greedy]).zip(expected).enumerate()
                    {
                        if trial != 0 {
                            batch.restore(victim_mark).unwrap();
                        }
                        assert_eq!(batch.tick, 0);
                        let plan = arm.plan().unwrap();
                        assert_eq!(batch.victim.plan(), plan);
                        assert!(
                            batch
                                .pool
                                .sessions
                                .iter()
                                .all(|session| session.plan() == plan)
                        );
                        assert_eq!(logits.len(), cold_logits.len());
                        assert!(
                            logits
                                .iter()
                                .zip(&cold_logits)
                                .all(|(a, b)| a.to_bits() == b.to_bits())
                        );
                        let (outcome, mut evidence) = run(&mut batch, logits.clone(), sampling);
                        assert_eq!(outcome.ids, cold.ids, "{name} trial {trial}");
                        assert_eq!(outcome.ids.len(), budget);
                        assert_eq!(outcome.stop, cold.stop);
                        assert_eq!(outcome.coverage.hits, cold.coverage.hits);
                        assert_eq!(outcome.coverage.fallback, cold.coverage.fallback);
                        evidence.coverage = outcome.coverage;
                        cold_evidence.coverage = cold.coverage;
                        assert_eq!(evidence.fields().unwrap(), cold_evidence.fields().unwrap());
                    }
                    assert_eq!(pool.prefills, neighbors.len());
                }
            }
        }

        #[test]
        fn neighbor_pool_matches_fresh_batches_across_cases_and_arms() {
            struct FreshBatch<'a, 't> {
                arm: Arm<'a>,
                sessions: Vec<TextSession<'a>>,
                neighbors: &'t [NeighborTokens],
                tick: usize,
            }

            impl<'a, 't> FreshBatch<'a, 't> {
                fn new(
                    arm: &Arm<'a>,
                    neighbors: &'t [NeighborTokens],
                    prompt: &[u32],
                    context: usize,
                    neighbor_budget: usize,
                ) -> (Self, Vec<f32>) {
                    let mut sessions = Vec::with_capacity(neighbors.len() + 1);
                    let (victim, logits, _) = prefill(arm, prompt, context).unwrap();
                    sessions.push(victim);
                    for lane in neighbors {
                        let lane_context = lane.prompt.len() + neighbor_budget;
                        sessions.push(prefill(arm, &lane.prompt, lane_context).unwrap().0);
                    }
                    assert!(sessions.iter().all(|s| s.savepoint_depth() == 0));
                    (
                        Self {
                            arm: *arm,
                            sessions,
                            neighbors,
                            tick: 0,
                        },
                        logits,
                    )
                }

                fn replace_victim(&mut self, prompt: &[u32], context: usize) -> Vec<f32> {
                    drop(self.sessions.remove(0));
                    let (session, logits, _) = prefill(&self.arm, prompt, context).unwrap();
                    assert_eq!(session.savepoint_depth(), 0);
                    self.sessions.insert(0, session);
                    logits
                }

                fn decode(
                    &mut self,
                    token: u32,
                    capture: Option<i32>,
                    sampling: &SamplingSpec,
                ) -> DecodeTick {
                    let inputs = std::iter::once(token).chain(
                        self.neighbors
                            .iter()
                            .map(|lane| lane.continuation[self.tick % lane.continuation.len()]),
                    );
                    let mut lanes: Vec<_> = self.sessions.iter_mut().zip(inputs).collect();
                    let width = lanes.len();
                    let prior = dsv41_verify_nax_hits();
                    let token = if sampling.is_greedy_unconstrained() {
                        self.arm
                            .gate
                            .batch_decode(&mut lanes, None, capture)
                            .unwrap()[0]
                    } else {
                        let greedy = SamplingSpec::default();
                        let reads: Vec<_> = std::iter::once((sampling, None))
                            .chain(std::iter::repeat_n((&greedy, None), width - 1))
                            .collect();
                        self.arm
                            .gate
                            .model()
                            .unwrap()
                            .decode_sampled_batch(&mut lanes, &reads)
                            .unwrap()
                            .into_iter()
                            .collect::<std::result::Result<Vec<_>, _>>()
                            .unwrap()[0]
                    };
                    let hits = dsv41_verify_nax_hits().wrapping_sub(prior);
                    self.tick += 1;
                    DecodeTick { token, width, hits }
                }

                fn generate(
                    &mut self,
                    mut logits: Vec<f32>,
                    limit: usize,
                    sampling: &SamplingSpec,
                    eos: &[u32],
                    evidence: &mut Evidence<'_>,
                ) -> Generation {
                    let mut ids = Vec::new();
                    let mut coverage = Coverage::default();
                    if !sampling.is_greedy_unconstrained() {
                        for session in &mut self.sessions {
                            session
                                .set_plan(session.plan().for_sampled_decode())
                                .unwrap();
                        }
                    }
                    let mut token =
                        draw(&mut logits, sampling, self.sessions[0].consumed(), evidence).unwrap();
                    let stop = loop {
                        ids.push(token);
                        if eos.contains(&token) {
                            break StopReason::EndTurn;
                        }
                        if ids.len() == limit {
                            break StopReason::MaxOutputTokens;
                        }
                        let exact = evidence
                            .perturbation
                            .is_some()
                            .then(|| peek_exact(&mut self.sessions[0], token).unwrap());
                        let next = self.decode(token, None, sampling);
                        evidence.width = evidence.width.max(next.width);
                        if sampling.is_greedy_unconstrained() {
                            coverage.observe(next.hits);
                        }
                        token = match exact {
                            Some(mut logits) => {
                                draw(&mut logits, sampling, self.sessions[0].consumed(), evidence)
                                    .unwrap()
                            }
                            None => next.token,
                        };
                    };
                    Generation {
                        ids,
                        stop,
                        coverage,
                    }
                }
            }

            let (primary, _) = super::super::deepseek_fixture::Fixture::new();
            let lower = super::super::deepseek_fixture::Fixture::with_affine_dense(64);
            let chat = chat::Chat::load(&primary.0).unwrap();
            let width = 16;
            let neighbors: Vec<_> = (1..width)
                .map(|lane| NeighborTokens {
                    prompt: (16..32 + lane as u32).collect(),
                    continuation: vec![32 + lane as u32, 49, 53, 61, 72],
                })
                .collect();
            let greedy = SamplingSpec::default();
            let seeds = [7_u64, 8];
            let case_specs = [
                ((16..52).collect::<Vec<_>>(), vec![60, 61, 62], 4usize),
                ((50..91).collect::<Vec<_>>(), vec![63, 64, 65, 66], 6usize),
            ];
            // Keep pool_budget strictly larger than every comparison case budget.
            let pool_budget = 24usize;

            let gate = load(primary.0.clone(), width, Plan::C_DS41_VERIFY_NAX).unwrap();
            let has_nax = gate.model().unwrap().has_dsv41_verify_nax();
            let exact = Arm {
                gate: &gate,
                quant: "q6",
                candidate_plan: None,
                plan: Plan::EXACT,
                one_ulp: false,
            };
            let one_ulp = Arm {
                one_ulp: true,
                ..exact
            };
            let candidate = Arm {
                candidate_plan: Some("C_DS41_VERIFY_NAX"),
                plan: Plan::C_DS41_VERIFY_NAX,
                ..exact
            };

            let mut lazy = LazyNeighborPool::new(&gate, &neighbors, pool_budget);
            assert!(lazy.pools.is_empty());

            let mut reference_spools = Vec::new();
            let mut fixtures = Vec::new();

            for (case_idx, (prompt, targets, budget)) in case_specs.iter().enumerate() {
                let context = prompt.len() + *budget;
                let (mut fresh_greedy, fresh_logits) =
                    FreshBatch::new(&exact, &neighbors, prompt, context, *budget);
                let mut greedy_ev = exact.evidence(0).unwrap();
                let baseline_greedy =
                    fresh_greedy.generate(fresh_logits, *budget, &greedy, chat.eos_ids(), &mut greedy_ev);
                let end = baseline_greedy.ids.len()
                    - usize::from(baseline_greedy.stop == StopReason::EndTurn);
                let expected_answer = chat
                    .tokenizer
                    .decode(&baseline_greedy.ids[..end], true)
                    .unwrap();
                assert!(!expected_answer.trim().is_empty());

                let fixture: Comparison = serde_json::from_value(json!({
                    "prompt_ids": prompt,
                    "reference_ids": targets,
                    "expected_answer": expected_answer,
                    "context_tokens": 256,
                    "max_output_tokens": budget,
                    "temperature": 0.8,
                }))
                .unwrap();
                let work = ComparisonWork::new(&fixture, &chat, 0).unwrap();
                let pool = lazy.get_or_init(Plan::EXACT).unwrap();

                // 1. Compare exact_teacher against a zero-savepoint FreshBatch teacher.
                let mut pooled_ulp_ev = one_ulp.evidence(0).unwrap();
                let mut pooled_cand_ev = candidate.evidence(0).unwrap();
                let mut pooled_spool = Vec::new();
                let [e_tot, u_tot, c_tot] = if has_nax {
                    let totals = exact_teacher(
                        &exact,
                        &candidate,
                        &work,
                        pool,
                        pooled_ulp_ev.perturbation.as_mut().unwrap(),
                        &mut pooled_cand_ev.coverage,
                        &mut pooled_spool,
                    )
                    .unwrap();

                    let mut fresh_exact = exact.gate.session(work.context, Plan::EXACT).unwrap();
                    let fresh_exact_seed = fresh_exact.prefill(&work.prompt).unwrap().logits;
                    let (mut fresh_cand, fresh_cand_seed) =
                        FreshBatch::new(&candidate, &neighbors, &work.prompt, work.context, *budget);
                    let mut fresh_totals: [Totals; 3] = std::array::from_fn(|_| Totals::default());
                    let mut fresh_spool = Vec::new();
                    let mut fresh_bytes = Vec::new();
                    let mut fresh_ulp = Perturbation::default();
                    let mut fresh_cov = Coverage::default();
                    let mut record_ref = |logits: &[f32], target| {
                        write_reference(&mut fresh_spool, &mut fresh_bytes, logits).unwrap();
                        fresh_totals[0].add(score(logits, logits, target).unwrap());
                        let mut perturbed = logits.to_vec();
                        fresh_ulp.apply(&mut perturbed).unwrap();
                        fresh_totals[1].add(score(logits, &perturbed, target).unwrap());
                    };
                    let mut fresh_cand_total = Totals::default();
                    fresh_cand_total
                        .add(score(&fresh_exact_seed, &fresh_cand_seed, work.targets[0]).unwrap());
                    record_ref(&fresh_exact_seed, work.targets[0]);
                    for pair in work.targets.windows(2) {
                        let (token, target) = (pair[0], pair[1]);
                        record_ref(&peek_exact(&mut fresh_exact, token).unwrap(), target);
                        fresh_exact.decode_greedy_capture(token, 0).unwrap();
                        let tick = fresh_cand.decode(token, Some(1), &greedy);
                        fresh_cov.observe(tick.hits);
                        let stats = TextSession::compare_captured(
                            &mut fresh_exact,
                            &mut fresh_cand.sessions[0],
                            Some(target),
                        )
                        .unwrap();
                        fresh_cand_total
                            .add((f64::from(stats.kl_full.max(0.0)), f64::from(stats.nll_cand)));
                    }
                    fresh_totals[2] = fresh_cand_total;
                    assert_eq!(pooled_spool, fresh_spool, "case {case_idx} teacher spool");
                    assert_eq!(pooled_cand_ev.coverage.hits, fresh_cov.hits);
                    assert_eq!(pooled_cand_ev.coverage.fallback, fresh_cov.fallback);
                    for i in 0..3 {
                        assert_eq!(
                            totals[i].kl.to_bits(),
                            fresh_totals[i].kl.to_bits(),
                            "case {case_idx} teacher kl[{i}]"
                        );
                        assert_eq!(
                            totals[i].nll.to_bits(),
                            fresh_totals[i].nll.to_bits(),
                            "case {case_idx} teacher nll[{i}]"
                        );
                    }
                    totals
                } else {
                    // Build a real reference spool for lower_teacher even on non-NAX hosts.
                    let mut ref_session = exact.gate.session(work.context, Plan::EXACT).unwrap();
                    let mut ref_logits = ref_session.prefill(&work.prompt).unwrap().logits;
                    let mut bytes = Vec::new();
                    for (idx, _) in work.targets.iter().enumerate() {
                        if idx != 0 {
                            ref_logits = ref_session.decode(work.targets[idx - 1]).unwrap().logits;
                        }
                        write_reference(&mut pooled_spool, &mut bytes, &ref_logits).unwrap();
                    }
                    std::array::from_fn(|_| Totals::default())
                };

                // 2. Verify timed_decode step-by-step tokens after nested StepMark warmup
                //    against a zero-savepoint FreshBatch, plus raw greedy & sampled token IDs.
                let inputs = &work.targets[..work.targets.len() - 1];
                for (arm_name, arm, tot, ev_template) in [
                    ("exact", &exact, e_tot, exact.evidence(0).unwrap()),
                    ("one_ulp", &one_ulp, u_tot, pooled_ulp_ev),
                    ("candidate", &candidate, c_tot, pooled_cand_ev),
                ] {
                    let (speed, obs_w, timing_cov) = timed_decode(arm, &work, pool).unwrap();
                    assert!(speed.is_finite() && speed > 0.0);
                    assert_eq!(obs_w, width);

                    // Step-by-step timed_decode token parity after nested StepMark warmup.
                    let (mut step_batch, _, _) =
                        Batch::new(arm, pool, &work.prompt, work.context, *budget).unwrap();
                    let v_mark = step_batch.savepoint().unwrap();
                    let n_marks: Vec<_> = step_batch
                        .pool
                        .sessions
                        .iter_mut()
                        .map(|s| s.savepoint().unwrap())
                        .collect();
                    step_batch.decode(inputs[0], None, &greedy).unwrap();
                    step_batch.victim.rollback(v_mark).unwrap();
                    step_batch.victim.commit(v_mark).unwrap();
                    for (s, m) in step_batch.pool.sessions.iter_mut().zip(n_marks) {
                        s.rollback(m).unwrap();
                        s.commit(m).unwrap();
                    }
                    step_batch.tick = 0;
                    assert_eq!(step_batch.victim.savepoint_depth(), 0);
                    let expected_plan = arm.plan().unwrap();
                    for (s, lane) in step_batch.pool.sessions.iter().zip(&neighbors) {
                        assert_eq!(s.savepoint_depth(), 1);
                        assert_eq!(s.consumed(), lane.prompt.len());
                        assert_eq!(s.plan(), expected_plan);
                    }
                    let (mut fresh_timed, _) =
                        FreshBatch::new(arm, &neighbors, &work.prompt, work.context, *budget);
                    let mut fresh_timing_cov = Coverage::default();
                    for &tok in inputs {
                        let p_tick = step_batch.decode(tok, None, &greedy).unwrap();
                        let f_tick = fresh_timed.decode(tok, None, &greedy);
                        assert_eq!(p_tick.token, f_tick.token, "case {case_idx} {arm_name} timed token");
                        assert_eq!(p_tick.hits, f_tick.hits, "case {case_idx} {arm_name} timed hits");
                        fresh_timing_cov.observe(f_tick.hits);
                    }
                    assert_eq!(timing_cov.hits, fresh_timing_cov.hits);
                    assert_eq!(timing_cov.fallback, fresh_timing_cov.fallback);
                    drop(step_batch);

                    // Raw greedy + sampled token IDs vs zero-savepoint FreshBatch.
                    let (mut pooled_batch, pooled_logits, _) =
                        Batch::new(arm, pool, &work.prompt, work.context, *budget).unwrap();
                    let victim_mark = pooled_batch.savepoint().unwrap();
                    let trials: Vec<SamplingSpec> = std::iter::once(greedy.clone())
                        .chain(seeds.iter().map(|&seed| SamplingSpec {
                            seed,
                            temperature: work.fixture.temperature,
                            ..SamplingSpec::default()
                        }))
                        .collect();
                    for (trial, spec) in trials.iter().enumerate() {
                        if trial != 0 {
                            pooled_batch.restore(victim_mark).unwrap();
                        }
                        let mut p_ev = arm.evidence(0).unwrap();
                        let p_gen = pooled_batch
                            .generate(
                                pooled_logits.clone(),
                                *budget,
                                spec,
                                chat.eos_ids(),
                                &mut p_ev,
                                |_| Ok(false),
                            )
                            .unwrap();
                        let (mut f_batch, f_logits) =
                            FreshBatch::new(arm, &neighbors, &work.prompt, work.context, *budget);
                        let mut f_ev = arm.evidence(0).unwrap();
                        let f_gen =
                            f_batch.generate(f_logits, *budget, spec, chat.eos_ids(), &mut f_ev);
                        assert_eq!(
                            p_gen.ids, f_gen.ids,
                            "case {case_idx} {arm_name} trial {trial} ids"
                        );
                        assert_eq!(p_gen.stop, f_gen.stop);
                        assert_eq!(p_gen.coverage.hits, f_gen.coverage.hits);
                        assert_eq!(p_gen.coverage.fallback, f_gen.coverage.fallback);
                    }
                    drop(pooled_batch);

                    // Full comparison_observation with real expected_answer (non-constant grade).
                    let row = comparison_observation(
                        arm,
                        &work,
                        &chat,
                        pool,
                        &seeds,
                        ev_template,
                        tot,
                        None,
                    )
                    .unwrap();
                    if arm_name == "exact" {
                        assert_eq!(row["task_correct"], true, "case {case_idx} exact must grade true");
                        assert_eq!(row["format_ok"], true, "case {case_idx} exact format_ok");
                    }
                }

                reference_spools.push(pooled_spool);
                fixtures.push(fixture);
            }

            // 3. Multi-turn replay progression + arm switches on the same LazyNeighborPool
            //    compared against zero-savepoint FreshBatch::replace_victim.
            let replay_prompts = [
                (16..40).collect::<Vec<_>>(),
                (20..48).collect::<Vec<_>>(),
                (24..54).collect::<Vec<_>>(),
            ];
            let replay_turn_budget = 3usize;
            for (arm_name, arm) in [
                ("exact", &exact),
                ("one_ulp", &one_ulp),
                ("candidate", &candidate),
                ("exact_again", &exact),
            ] {
                let mut victim = None::<TextSession<'_>>;
                let mut tick = 0usize;
                let mut fresh_replay = None::<FreshBatch<'_, '_>>;
                for (turn, prompt) in replay_prompts.iter().enumerate() {
                    let context = prompt.len() + replay_turn_budget;
                    let initialized = victim.take().is_some();
                    let arm_plan = arm.plan().unwrap();
                    let pool = lazy.get_or_init(arm_plan).unwrap();
                    if !initialized {
                        pool.prepare(arm_plan, replay_prompts.len() * replay_turn_budget)
                            .unwrap();
                        tick = 0;
                    }
                    let (session, p_logits, _) = prefill(arm, prompt, context).unwrap();
                    let mut p_batch = Batch {
                        arm: *arm,
                        victim: session,
                        pool,
                        tick,
                    };
                    let mut p_ev = arm.evidence(0).unwrap();
                    let p_gen = p_batch
                        .generate(p_logits, replay_turn_budget, &greedy, &[], &mut p_ev, |_| {
                            Ok(false)
                        })
                        .unwrap();
                    tick = p_batch.tick;
                    let p_neighbor_consumed: Vec<usize> =
                        p_batch.pool.sessions.iter().map(TextSession::consumed).collect();
                    victim = Some(p_batch.victim);

                    let f_logits = match &mut fresh_replay {
                        Some(batch) => batch.replace_victim(prompt, context),
                        slot @ None => {
                            let (batch, logits) = FreshBatch::new(
                                arm,
                                &neighbors,
                                prompt,
                                context,
                                replay_prompts.len() * replay_turn_budget,
                            );
                            *slot = Some(batch);
                            logits
                        }
                    };
                    let f_batch = fresh_replay.as_mut().unwrap();
                    let mut f_ev = arm.evidence(0).unwrap();
                    let f_gen = f_batch.generate(f_logits, replay_turn_budget, &greedy, &[], &mut f_ev);
                    let f_neighbor_consumed: Vec<usize> = f_batch.sessions[1..]
                        .iter()
                        .map(TextSession::consumed)
                        .collect();

                    assert_eq!(p_gen.ids, f_gen.ids, "replay {arm_name} turn {turn} ids");
                    assert_eq!(tick, f_batch.tick, "replay {arm_name} turn {turn} tick");
                    assert_eq!(tick, (turn + 1) * (replay_turn_budget - 1));
                    assert_eq!(
                        p_neighbor_consumed, f_neighbor_consumed,
                        "replay {arm_name} turn {turn} neighbor consumed"
                    );
                    for (&c, lane) in p_neighbor_consumed.iter().zip(&neighbors) {
                        assert_eq!(c, lane.prompt.len() + tick);
                    }
                }
            }

            assert_eq!(lazy.pools.len(), 1);
            let pool = &lazy.pools[0];
            assert_eq!(pool.prefills, neighbors.len());
            assert!(pool.sessions.iter().all(|s| s.savepoint_depth() == 1));
            let cand_plan = candidate.plan().unwrap();
            lazy.get_or_init(cand_plan)
                .unwrap()
                .prepare(cand_plan, pool_budget)
                .unwrap();
            for (session, lane) in lazy.pools[0].sessions.iter().zip(&neighbors) {
                assert_eq!(session.plan(), cand_plan);
                assert_eq!(session.consumed(), lane.prompt.len());
                assert_eq!(session.savepoint_depth(), 1);
            }

            // 4. lower_quant arm with real lower_teacher totals (non-zero KL) vs zero-savepoint FreshBatch.
            let lower_gate = load(lower.0.clone(), width, Plan::EXACT).unwrap();
            let lower_arm = Arm {
                gate: &lower_gate,
                quant: "q4",
                candidate_plan: None,
                plan: Plan::EXACT,
                one_ulp: false,
            };
            let mut lower_lazy = LazyNeighborPool::new(&lower_gate, &neighbors, pool_budget);
            for (case_idx, (fixture, spool)) in fixtures.iter().zip(&reference_spools).enumerate() {
                let work = ComparisonWork::new(fixture, &chat, 0).unwrap();
                let budget = work.fixture.max_output_tokens;
                let mut reader = spool.as_slice();
                let totals = lower_teacher(&lower_arm, &work, &mut reader).unwrap();
                assert!(reader.is_empty());
                assert!(totals.kl > 0.0 && totals.kl.is_finite(), "case {case_idx} lower kl");
                assert!(totals.nll.is_finite());

                let pool = lower_lazy.get_or_init(Plan::EXACT).unwrap();
                let inputs = &work.targets[..work.targets.len() - 1];
                let (lower_speed, lower_w, lower_timing_cov) =
                    timed_decode(&lower_arm, &work, pool).unwrap();
                assert!(lower_speed.is_finite() && lower_speed > 0.0);
                assert_eq!(lower_w, width);
                assert!(pool.warmed_steps >= inputs.len());

                let (mut lower_step_batch, _, _) =
                    Batch::new(&lower_arm, pool, &work.prompt, work.context, budget).unwrap();
                let lv_mark = lower_step_batch.savepoint().unwrap();
                let ln_marks: Vec<_> = lower_step_batch
                    .pool
                    .sessions
                    .iter_mut()
                    .map(|s| s.savepoint().unwrap())
                    .collect();
                lower_step_batch.decode(inputs[0], None, &greedy).unwrap();
                lower_step_batch.victim.rollback(lv_mark).unwrap();
                lower_step_batch.victim.commit(lv_mark).unwrap();
                for (s, m) in lower_step_batch.pool.sessions.iter_mut().zip(ln_marks) {
                    s.rollback(m).unwrap();
                    s.commit(m).unwrap();
                }
                lower_step_batch.tick = 0;
                let (mut fresh_lower_timed, _) =
                    FreshBatch::new(&lower_arm, &neighbors, &work.prompt, work.context, budget);
                let mut fresh_lower_cov = Coverage::default();
                for &tok in inputs {
                    let p_tick = lower_step_batch.decode(tok, None, &greedy).unwrap();
                    let f_tick = fresh_lower_timed.decode(tok, None, &greedy);
                    assert_eq!(p_tick.token, f_tick.token, "lower case {case_idx} timed token");
                    assert_eq!(p_tick.hits, f_tick.hits, "lower case {case_idx} timed hits");
                    fresh_lower_cov.observe(f_tick.hits);
                }
                assert_eq!(lower_timing_cov.hits, fresh_lower_cov.hits);
                assert_eq!(lower_timing_cov.fallback, fresh_lower_cov.fallback);
                drop(lower_step_batch);

                let (mut p_batch, p_logits, _) =
                    Batch::new(&lower_arm, pool, &work.prompt, work.context, budget).unwrap();
                let v_mark = p_batch.savepoint().unwrap();
                for (trial, spec) in [
                    greedy.clone(),
                    SamplingSpec {
                        seed: seeds[0],
                        temperature: work.fixture.temperature,
                        ..SamplingSpec::default()
                    },
                ]
                .iter()
                .enumerate()
                {
                    if trial != 0 {
                        p_batch.restore(v_mark).unwrap();
                    }
                    let mut p_ev = lower_arm.evidence(0).unwrap();
                    let p_gen = p_batch
                        .generate(p_logits.clone(), budget, spec, chat.eos_ids(), &mut p_ev, |_| {
                            Ok(false)
                        })
                        .unwrap();
                    let (mut f_batch, f_logits) =
                        FreshBatch::new(&lower_arm, &neighbors, &work.prompt, work.context, budget);
                    let mut f_ev = lower_arm.evidence(0).unwrap();
                    let f_gen =
                        f_batch.generate(f_logits, budget, spec, chat.eos_ids(), &mut f_ev);
                    assert_eq!(p_gen.ids, f_gen.ids, "lower case {case_idx} trial {trial}");
                }
                drop(p_batch);

                let row = comparison_observation(
                    &lower_arm,
                    &work,
                    &chat,
                    pool,
                    &seeds,
                    lower_arm.evidence(0).unwrap(),
                    totals,
                    None,
                )
                .unwrap();
                assert!(row["kl"].as_f64().unwrap() > 0.0);
            }
            assert_eq!(lower_lazy.pools[0].prefills, neighbors.len());
        }

        #[test]
        fn comparison_cli_runs_both_checkpoints_and_emits_all_arms() {
            let (primary, _) = super::super::deepseek_fixture::Fixture::new();
            let lower = super::super::deepseek_fixture::Fixture::with_affine_dense(64);
            let tokenizer_config = lower.0.join("tokenizer_config.json");
            let config: Value =
                serde_json::from_slice(&fs::read(&tokenizer_config).unwrap()).unwrap();
            fs::write(
                tokenizer_config,
                serde_json::to_string_pretty(&config).unwrap(),
            )
            .unwrap();
            let mut input = envelope();
            let mut suite: Value =
                serde_json::from_str(input["suite_json"].as_str().unwrap()).unwrap();
            let fingerprint = |path: &Path| {
                let gate = load(path.to_owned(), 16, Plan::C_DS41_VERIFY_NAX).unwrap();
                hex_sha256(&gate.model().unwrap().source_weight_fingerprint().unwrap())
            };
            suite["source_weight_fingerprints"] = json!({
                "q6": fingerprint(&primary.0),
                "q4": fingerprint(&lower.0),
            });
            let suite = suite.to_string();
            input["matrix"]["scope"]["suite_sha256"] = json!(digest(suite.as_bytes()));
            input["suite_json"] = json!(suite);
            for arm in ARMS {
                input["matrix"]["arms"][arm]["argv"][2] = json!(if arm == "lower_quant" {
                    &lower.0
                } else {
                    &primary.0
                });
            }
            let has_nax = load(primary.0.clone(), 16, Plan::C_DS41_VERIFY_NAX)
                .unwrap()
                .model()
                .unwrap()
                .has_dsv41_verify_nax();
            let mut output = Vec::new();
            let collected = run_with_io(
                ["--fast-gate-v1".into()],
                input.to_string().as_bytes(),
                &mut output,
            );
            if !has_nax {
                assert!(
                    collected
                        .unwrap_err()
                        .to_string()
                        .contains("no reference token was scored")
                );
                assert!(output.is_empty());
                return;
            }
            collected.unwrap();
            let mut rows = output.as_slice().lines();
            let row: Value = serde_json::from_str(&rows.next().unwrap().unwrap()).unwrap();
            assert!(rows.next().is_none());
            assert_eq!(row["kind"], "comparison");
            assert_eq!(row["case_id"], "answer");
            assert_eq!(row["neighbor"], "short_answer");
            assert_eq!(row["reference_tokens"], 2);
            assert_eq!(row["arms"].as_object().unwrap().len(), 4);
            assert_eq!(row["arms"]["exact"]["kl"], 0.0);
            assert!(
                row["arms"]["lower_quant"]["kl"].as_f64().unwrap() > 0.0,
                "{row}"
            );
            assert_eq!(row["arms"]["one_ulp"]["max_perturbation_ulp"], 1);
            assert!(
                row["arms"]["one_ulp"]["ulp_perturbations"]
                    .as_u64()
                    .unwrap()
                    >= 512
            );
            for arm in ARMS {
                let fields = &row["arms"][arm];
                assert_eq!(fields["observed_W"], 16, "{row}");
                assert_eq!(
                    fields["observed_quant"],
                    if arm == "lower_quant" { "q4" } else { "q6" }
                );
                assert_eq!(fields["observed_context_bucket"], 0);
                assert_eq!(fields["observed_external_draft"], false);
                assert!(fields["nll"].as_f64().unwrap().is_finite());
                assert!(fields["speed"].as_f64().unwrap() > 0.0);
                assert!(fields["task_correct"].is_boolean() && fields["format_ok"].is_boolean());
                assert_eq!(fields["sampled"].as_array().unwrap().len(), 2);
            }
            let candidate = &row["arms"]["candidate"];
            let hits = candidate["coverage_hits"].as_u64().unwrap();
            assert!(hits > 0);
            assert!(candidate["speed_coverage_hits"].as_u64().unwrap() > 0);
            assert_eq!(candidate["applied_plan"], "C_DS41_VERIFY_NAX");
            assert_eq!(candidate["stock_fallback"], false);
        }

        #[test]
        fn observed_bucket_comes_from_tokens_and_output_budget() {
            assert_eq!(request_context(8000, 192, 20_000, 0).unwrap(), 8192);
            assert!(request_context(8000, 193, 20_000, 0).is_err());
            assert!(request_context(8000, 193, 8192, 1).is_err());
            assert!(request_context(usize::MAX, 1, usize::MAX, 5).is_err());
        }

        #[test]
        fn single_reference_token_cannot_earn_candidate_coverage() {
            let (checkpoint, _) = super::super::deepseek_fixture::Fixture::new();
            let chat = chat::Chat::load(&checkpoint.0).unwrap();
            let fixture: Comparison = serde_json::from_value(json!({
                "prompt_ids": [20, 21], "reference_ids": [23], "expected_answer": "token23",
                "context_tokens": 256, "max_output_tokens": 8, "temperature": 0.8,
            }))
            .unwrap();
            let error = ComparisonWork::new(&fixture, &chat, 0).err().unwrap();
            assert!(error.to_string().contains("candidate decode after prefill"));
        }

        #[test]
        fn replay_finishes_only_after_twenty_tools_and_a_closed_end_turn() {
            let kind = DialectKind::DeepSeek41;
            let eos = 1;
            let dsml = 8;
            let ids = ControlIds::resolve(
                kind,
                |token| match token {
                    "<think>" => Some(5),
                    "</think>" => Some(6),
                    "<｜System｜>" => Some(7),
                    "<｜User｜>" => Some(3),
                    "<｜Assistant｜>" => Some(4),
                    "<｜begin▁of▁sentence｜>" => Some(0),
                    "｜DSML｜" => Some(dsml),
                    _ => None,
                },
                &[eos],
            )
            .unwrap();
            let dialect = Dialect::new(kind, ids).unwrap();
            let fixture = Replay {
                prompt: "Run each tool".into(),
                system: None,
                tools: vec![json!({"type":"function", "name":"echo", "parameters": {
                    "type":"object", "properties":{"value":{"type":"integer"}}
                }})],
                turns: (0..20)
                    .map(|i| ExpectedTool {
                        name: "echo".into(),
                        arguments: serde_json::from_value(json!({"value": i})).unwrap(),
                        result: format!("lookup result {i}"),
                    })
                    .collect(),
                context_tokens: 8192,
            };

            for (finish, expected, tokens, bucket) in [
                ("complete", true, 22, 0),
                ("open_envelope", false, 22, 0),
                ("empty_envelope", false, 23, 0),
                ("whitespace_envelope", false, 24, 0),
                ("truncated", false, 4096, 0),
                ("cross_bucket", false, 0, 0),
            ] {
                let mut turn = 0;
                let rendered = Cell::new(0);
                let result = play_replay(
                    &fixture,
                    &dialect,
                    bucket,
                    |messages| {
                        let step = rendered.get();
                        assert_eq!(messages.len(), 1 + step * 2);
                        if step > 0 {
                            assert_eq!(
                                messages.last().unwrap()["content"],
                                fixture.turns[step - 1].result
                            );
                        }
                        rendered.set(step + 1);
                        let prompt = if finish == "cross_bucket" {
                            4096 + step * 2
                        } else {
                            10 + step
                        };
                        Ok(vec![17; prompt])
                    },
                    |_, _, remaining, feed| {
                        let ordinary = 17;
                        let (ids, stop) = if turn < REPLAY_ROUNDS {
                            let text = format!(
                                concat!(
                                    "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"echo\">\n",
                                    "<｜DSML｜ parameter name=\"value\" string=\"false\">{}</｜DSML｜ parameter>\n",
                                    "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
                                ),
                                turn
                            );
                            assert_eq!(feed(ordinary, text.as_bytes()), Step::StopAfterFirstCall);
                            (vec![ordinary], StopReason::ToolCalls)
                        } else if finish == "truncated" {
                            for _ in 0..remaining {
                                assert_eq!(feed(ordinary, b"word "), Step::Continue);
                            }
                            (vec![ordinary; remaining], StopReason::MaxOutputTokens)
                        } else if finish == "empty_envelope" {
                            assert_eq!(feed(ordinary, "<｜DSML｜".as_bytes()), Step::Continue);
                            assert_eq!(
                                feed(ordinary, " calls></｜DSML｜ calls>".as_bytes()),
                                Step::Continue
                            );
                            (vec![ordinary, ordinary, eos], StopReason::EndTurn)
                        } else if finish == "whitespace_envelope" {
                            assert_eq!(feed(ordinary, b"<"), Step::Continue);
                            assert_eq!(feed(dsml, &[]), Step::Continue);
                            assert_eq!(
                                feed(ordinary, " calls> \t\n </｜DSML｜ calls>".as_bytes()),
                                Step::Continue
                            );
                            (vec![ordinary, dsml, ordinary, eos], StopReason::EndTurn)
                        } else {
                            let text: &[u8] = if finish == "open_envelope" {
                                "<｜DSML｜ calls>".as_bytes()
                            } else {
                                b"Complete."
                            };
                            assert_eq!(feed(ordinary, text), Step::Continue);
                            (vec![ordinary, eos], StopReason::EndTurn)
                        };
                        turn += 1;
                        Ok(Generation {
                            ids,
                            stop,
                            coverage: Coverage::default(),
                        })
                    },
                );
                if finish == "cross_bucket" {
                    assert!(
                        result
                            .err()
                            .unwrap()
                            .to_string()
                            .contains("bucket 1, expected 0")
                    );
                    assert_eq!(turn, 1);
                } else {
                    let result = result.unwrap();
                    assert_eq!(result.terminated, expected, "{finish}");
                    assert_eq!(result.tokens, tokens, "{finish}");
                    assert_eq!(result.turns.len(), REPLAY_ROUNDS);
                    assert!(
                        result
                            .turns
                            .iter()
                            .all(|turn| turn.parsed && turn.args_match)
                    );
                }
            }
        }

        #[test]
        fn shared_chat_rejects_different_hf_configuration_with_equal_vocabulary() {
            let (exact, _) = super::super::deepseek_fixture::Fixture::new();
            let (lower, _) = super::super::deepseek_fixture::Fixture::new();
            let lower_compat = lower.0.join("tokenizer-compat");
            fs::create_dir(&lower_compat).unwrap();
            let lower_source = lower.0.join("tokenizer.json");
            let lower_tokenizer = lower_compat.join("tokenizer.json");
            let mut config: Value =
                serde_json::from_slice(&fs::read(&lower_source).unwrap()).unwrap();
            fs::remove_file(lower_source).unwrap();
            fs::write(
                &lower_tokenizer,
                serde_json::to_vec_pretty(&config).unwrap(),
            )
            .unwrap();
            assert!(shared_chat(&exact.0, &lower.0).is_ok());

            config["normalizer"] = json!({"type": "Lowercase"});
            fs::write(&lower_tokenizer, serde_json::to_vec(&config).unwrap()).unwrap();
            let vocab = |path: &Path| {
                let chat::ChatTokenizer::Hf(tokenizer) = chat::Chat::load(path).unwrap().tokenizer
                else {
                    panic!("expected an HF tokenizer");
                };
                tokenizer.get_vocab(true)
            };
            assert_eq!(vocab(&exact.0), vocab(&lower.0));
            let error = shared_chat(&exact.0, &lower.0).err().unwrap();
            assert!(
                error
                    .to_string()
                    .contains("different HF tokenizer.json configurations")
            );
        }

        #[test]
        fn replay_receipt_keeps_only_attempted_turns() {
            let evidence = Evidence {
                quant: "q6",
                width: 16,
                context_bucket: 0,
                external_draft: false,
                candidate_plan: None,
                coverage: Coverage::default(),
                perturbation: None,
            };
            let arm = evidence.row(json!({
                "tokens": 53, "terminated": false, "turns": [
                    Turn { parsed: true, args_match: true }, Turn { parsed: false, args_match: false },
                ],
            })).unwrap();
            let row = record(
                "tool_call",
                "replay",
                std::array::from_fn(|_| arm.clone()),
                None,
            );
            assert_eq!(row["kind"], "replay");
            assert_eq!(row["arms"]["exact"]["tokens"], 53);
            assert_eq!(row["arms"]["exact"]["terminated"], false);
            assert_eq!(
                row["arms"]["exact"]["turns"][1],
                json!({"parsed": false, "args_match": false})
            );
            assert_eq!(row["arms"]["exact"]["turns"].as_array().unwrap().len(), 2);
            assert!(row.get("reference_tokens").is_none());
        }

        #[test]
        fn candidate_plan_and_width_matrix_validates_trellis_and_verify_plans() {
            let trellis_both = Plan::C_DS41_TRELLIS_PREFILL | Plan::C_DS41_TRELLIS_NAX;
            let all_three = Plan::C_DS41_VERIFY_NAX | trellis_both;
            assert_eq!(trellis_both.bits(), 0x0c00_0000);
            assert_eq!(all_three.bits(), 0x0e00_0000);

            let cases: &[(&str, usize, Option<Plan>)] = &[
                ("0x0c000000", 1, Some(trellis_both)),
                ("0xc000000", 2, Some(trellis_both)),
                ("0x0c000000", 16, Some(trellis_both)),
                ("0x0c000000", 32, Some(trellis_both)),
                ("0x0c000000", 33, None),
                ("C_DS41_TRELLIS_NAX", 1, Some(Plan::C_DS41_TRELLIS_NAX)),
                // Prefill-only plans without a decode acceleration bit are refused.
                ("C_DS41_TRELLIS_PREFILL", 1, None),
                ("C_DS41_PREFILL", 1, None),
                ("0x0c400000", 1, Some(trellis_both | Plan::C_DS41_PREFILL)),
                ("C_DS41_VERIFY_NAX", 1, None),
                ("C_DS41_VERIFY_NAX", 2, None),
                ("C_DS41_VERIFY_NAX", 15, None),
                ("C_DS41_VERIFY_NAX", 16, Some(Plan::C_DS41_VERIFY_NAX)),
                ("C_DS41_VERIFY_NAX", 32, Some(Plan::C_DS41_VERIFY_NAX)),
                ("0x0e000000", 1, None),
                ("0x0e000000", 2, None),
                ("0x0e000000", 15, None),
                ("0x0e000000", 16, Some(all_three)),
                ("0x0e000000", 32, Some(all_three)),
                ("0x0e400000", 16, Some(all_three | Plan::C_DS41_PREFILL)),
                ("EXACT", 16, None),
                ("0x0", 16, None),
                ("C_VERIFY_NAX_QMV", 16, None),
            ];
            for &(plan_str, width, expected) in cases {
                let request: Request =
                    serde_json::from_value(envelope_with(plan_str, width)).unwrap();
                match expected {
                    Some(expected_plan) => {
                        let (_, actual, _, _, _) = request
                            .validate()
                            .unwrap_or_else(|e| panic!("{plan_str} W={width}: {e}"));
                        assert_eq!(actual, expected_plan, "{plan_str} W={width}");
                    }
                    None => {
                        assert!(request.validate().is_err(), "{plan_str} W={width} should fail");
                    }
                }
            }

            // Per-bit decode coverage rejects partial hits.
            assert_eq!(candidate_decode_hits(Plan::C_DS41_VERIFY_NAX, 3, 0), Some(3));
            assert_eq!(candidate_decode_hits(Plan::C_DS41_VERIFY_NAX, 0, 5), None);
            assert_eq!(candidate_decode_hits(Plan::C_DS41_TRELLIS_NAX, 0, 5), Some(5));
            assert_eq!(candidate_decode_hits(Plan::C_DS41_TRELLIS_NAX, 3, 0), None);
            assert_eq!(candidate_decode_hits(trellis_both, 0, 5), Some(5));
            assert_eq!(candidate_decode_hits(trellis_both, 3, 0), None);
            assert_eq!(candidate_decode_hits(all_three, 3, 0), None);
            assert_eq!(candidate_decode_hits(all_three, 0, 5), None);
            assert_eq!(candidate_decode_hits(all_three, 3, 5), Some(8));

            // Per-bit leak checks reject unrequested NAX launches while allowing VERIFY_NAX -> trellis decode.
            assert!(check_decode_leaks(Plan::EXACT, 0, 0).is_ok());
            assert!(check_decode_leaks(Plan::EXACT, 1, 0).is_err());
            assert!(check_decode_leaks(Plan::EXACT, 0, 1).is_err());
            assert!(check_decode_leaks(Plan::C_DS41_VERIFY_NAX, 1, 1).is_ok());
            assert!(check_decode_leaks(Plan::C_DS41_TRELLIS_NAX, 0, 1).is_ok());
            assert!(check_decode_leaks(Plan::C_DS41_TRELLIS_NAX, 1, 1).is_err());
            assert!(check_prefill_leaks(Plan::EXACT, 0, 0).is_ok());
            assert!(check_prefill_leaks(Plan::EXACT, 1, 0).is_err());
            assert!(check_prefill_leaks(Plan::EXACT, 0, 1).is_err());
            assert!(check_prefill_leaks(Plan::C_DS41_TRELLIS_PREFILL, 1, 0).is_ok());
            assert!(check_prefill_leaks(Plan::C_DS41_TRELLIS_PREFILL, 1, 1).is_err());
            assert!(check_prefill_leaks(Plan::C_DS41_PREFILL, 0, 1).is_ok());
            assert!(check_prefill_leaks(Plan::C_DS41_PREFILL, 1, 1).is_err());

            // One frozen suite with 15 neighbors validates across W=1, 2, 4, 16.
            let wide = envelope_with("0x0c000000", 16);
            let frozen_suite = wide["suite_json"].as_str().unwrap().to_owned();
            let frozen_sha = digest(frozen_suite.as_bytes());
            for width in [1usize, 2, 4, 16] {
                let mut reused = envelope_with("0x0c000000", width);
                reused["suite_json"] = json!(frozen_suite);
                reused["matrix"]["scope"]["suite_sha256"] = json!(frozen_sha);
                let request: Request = serde_json::from_value(reused).unwrap();
                assert!(request.validate().is_ok(), "frozen suite reuse failed at W={width}");
            }

            // case_filter accepts valid subsets and rejects empty, duplicate or unknown entries.
            let mut filtered = envelope_with("C_DS41_VERIFY_NAX", 16);
            filtered["case_filter"] =
                json!([{"neighbor": "short_answer", "kind": "comparison", "case_id": "answer"}]);
            let (_, _, _, _, selected) = serde_json::from_value::<Request>(filtered.clone())
                .unwrap()
                .validate()
                .unwrap();
            assert_eq!(selected.unwrap().len(), 1);
            for bad in [
                json!([]),
                json!([
                    {"neighbor": "short_answer", "kind": "comparison", "case_id": "answer"},
                    {"neighbor": "short_answer", "kind": "comparison", "case_id": "answer"}
                ]),
                json!([{"neighbor": "short_answer", "kind": "comparison", "case_id": "missing"}]),
            ] {
                filtered["case_filter"] = bad;
                assert!(serde_json::from_value::<Request>(filtered.clone())
                    .unwrap()
                    .validate()
                    .is_err());
            }
        }

        #[test]
        fn singleton_width_one_comparison_and_generation_run_without_neighbors() {
            let (primary, _) = super::super::deepseek_fixture::Fixture::new();
            let chat = chat::Chat::load(&primary.0).unwrap();
            let plan = Plan::C_DS41_TRELLIS_PREFILL | Plan::C_DS41_TRELLIS_NAX;
            let gate = load(primary.0.clone(), 1, plan).unwrap();
            let exact = Arm {
                gate: &gate,
                quant: "q6",
                candidate_plan: None,
                plan: Plan::EXACT,
                one_ulp: false,
            };
            let one_ulp = Arm {
                one_ulp: true,
                ..exact
            };
            let candidate = Arm {
                candidate_plan: Some("0xc000000"),
                plan,
                ..exact
            };
            let fixture: Comparison = serde_json::from_value(json!({
                "prompt_ids": (16..52).collect::<Vec<_>>(),
                "reference_ids": [60, 61, 62],
                "expected_answer": "token24",
                "context_tokens": 256,
                "max_output_tokens": 4,
                "temperature": 0.8,
            }))
            .unwrap();
            let work = ComparisonWork::new(&fixture, &chat, 0).unwrap();
            let mut lazy = LazyNeighborPool::new(&gate, &[], 4);
            let exact_pool = lazy.get_or_init(exact.plan().unwrap()).unwrap();
            assert_eq!(exact_pool.prefills, 0);
            assert!(exact_pool.sessions.is_empty());

            let exact_row = comparison_observation(
                &exact,
                &work,
                &chat,
                exact_pool,
                &[7, 8],
                exact.evidence(0).unwrap(),
                Totals { kl: 0.0, nll: 1.0 },
                None,
            )
            .unwrap();
            assert_eq!(exact_row["observed_W"], 1);
            assert_eq!(exact_row["applied_plan"], "EXACT");
            let exact_speed = exact_row["speed"].as_f64().unwrap();
            let ulp_row = comparison_observation(
                &one_ulp,
                &work,
                &chat,
                exact_pool,
                &[7, 8],
                one_ulp.evidence(0).unwrap(),
                Totals { kl: 1e-9, nll: 1.0 },
                Some(exact_speed),
            )
            .unwrap();
            assert_eq!(ulp_row["observed_W"], 1);
            assert_eq!(ulp_row["speed"], exact_speed);
            assert_eq!(ulp_row["max_perturbation_ulp"], 1);

            let cand_pool = lazy.get_or_init(candidate.plan().unwrap()).unwrap();
            let (speed, width, timing) = timed_decode(&candidate, &work, cand_pool).unwrap();
            assert!(speed.is_finite() && speed > 0.0);
            assert_eq!(width, 1);
            // Fixture::new() has affine weights only, so Trellis NAX hits must stay zero and report fallback.
            assert_eq!(timing.hits, 0);
            assert!(timing.fallback);
            let cand_row = comparison_observation(
                &candidate,
                &work,
                &chat,
                cand_pool,
                &[7, 8],
                candidate.evidence(0).unwrap(),
                Totals { kl: 0.0, nll: 1.0 },
                None,
            )
            .unwrap();
            assert_eq!(cand_row["observed_W"], 1);
            assert_eq!(cand_row["coverage_hits"], 0);
            assert_eq!(cand_row["applied_plan"], Value::Null);
            assert_eq!(cand_row["stock_fallback"], true);
        }

        #[test]
        fn combined_trellis_plan_refuses_affine_only_checkpoint_without_trellis_hits() {
            let (primary, _) = super::super::deepseek_fixture::Fixture::new();
            let lower = super::super::deepseek_fixture::Fixture::with_affine_dense(64);
            let mut input = envelope_with("0xe000000", 16);
            let mut suite: Value =
                serde_json::from_str(input["suite_json"].as_str().unwrap()).unwrap();
            let plan = Plan::C_DS41_VERIFY_NAX
                | Plan::C_DS41_TRELLIS_PREFILL
                | Plan::C_DS41_TRELLIS_NAX;
            let fingerprint = |path: &Path| {
                let gate = load(path.to_owned(), 16, plan).unwrap();
                hex_sha256(&gate.model().unwrap().source_weight_fingerprint().unwrap())
            };
            suite["source_weight_fingerprints"] = json!({
                "q6": fingerprint(&primary.0),
                "q4": fingerprint(&lower.0),
            });
            let suite = suite.to_string();
            input["matrix"]["scope"]["suite_sha256"] = json!(digest(suite.as_bytes()));
            input["suite_json"] = json!(suite);
            for arm in ARMS {
                input["matrix"]["arms"][arm]["argv"][2] = json!(if arm == "lower_quant" {
                    &lower.0
                } else {
                    &primary.0
                });
            }
            let mut output = Vec::new();
            let err = run_with_io(
                ["--fast-gate-v1".into()],
                input.to_string().as_bytes(),
                &mut output,
            )
            .unwrap_err();
            assert!(
                err.to_string()
                    .contains("candidate prefill did not exercise requested NAX plan"),
                "unexpected error: {err}"
            );
            assert!(output.is_empty());
        }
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
    if args.iter().any(|arg| arg == "--fast-gate-v1") {
        if args != ["--fast-gate-v1"] {
            return Err("usage: vesperforge-lossy-gate --fast-gate-v1 (read a request from stdin)".into());
        }
        return fast_gate::run(input, output);
    }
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
