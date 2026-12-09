//! Same-process exact/candidate probes for `tools/lossy_gate.py`.
//!
//! usage: vesperforge-lossy-gate --model PATH --plan BITS [--glm-sparse-nax] [--mlx-cache-gib N]
//!
//! Reads one JSON probe per stdin line and writes one JSON result per stdout line:
//! - `rollback`: Stage-0. Decode N steps with the candidate plan, roll back, decode again;
//!   tokens and device health must be bit-identical.
//! - `teacher`: Stage-1. Teacher-force `targets` and compare the exact and candidate readouts
//!   of every position on the device (full-vocabulary KL, top-128 + tail KL, flips, NLL).
//! - `fr256`: free-run the candidate for `steps` tokens from a savepoint, roll back, then
//!   teacher-force that trajectory with the exact plan: same-policy KL per step and the
//!   relative Frobenius distance of the recurrent states every `probe_every` steps.
//! - `width`: the candidate decodes the same prompt at W=1 and at W=2 in both slot orders.
//! - `needles`: one prefill of a haystack, then every question from one savepoint.

#[path = "../chat.rs"]
mod chat;

use std::{
    cell::OnceCell,
    env,
    io::{self, BufRead, Write},
    path::PathBuf,
    process::ExitCode,
    time::Instant,
};

use serde::Deserialize;
use serde_json::{Value, json};
use vesperforge::{
    load_policy,
    precision::{Plan, VfHealth},
    text::{TextModel, TextSession},
};

unsafe extern "C" {
    fn vf_bench_set_cache_limit(bytes: u64) -> bool;
    fn vf_glm_wired_exchange(requested: u64, previous: *mut u64) -> bool;
}

struct WiredGuard(Option<u64>);

impl Drop for WiredGuard {
    fn drop(&mut self) {
        if let Some(previous) = self.0.take() {
            let mut applied = 0;
            unsafe {
                let _ = vf_glm_wired_exchange(previous, &mut applied);
            }
        }
    }
}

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
    Width { id: String, prompt_ids: Vec<u32>, #[serde(default = "default_steps")] steps: usize },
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
        #[serde(default)]
        teacher_steps: usize,
    },
}

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct Gate {
    model_path: PathBuf,
    sparse_nax: bool,
    wired_explicit: bool,
    model: OnceCell<TextModel>,
    chat: Option<chat::Chat>,
    plan: Plan,
}

impl Gate {
    fn model(&self) -> Result<&TextModel> {
        if let Some(m) = self.model.get() {
            return Ok(m);
        }
        if !self.wired_explicit && load_policy::Checkpoint::probe(&self.model_path).deepseek41 {
            load_policy::configure_deepseek41_wired(&self.model_path, 1)?;
        }
        let loaded = if self.sparse_nax {
            TextModel::load_glm_sparse_nax(&self.model_path)?
        } else {
            TextModel::load(&self.model_path)?
        };
        let _ = self.model.set(loaded);
        Ok(self.model.get().expect("model initialized"))
    }

    fn session(&self, context: usize, plan: Plan) -> Result<TextSession<'_>> {
        let mut session = self.model()?.session(context)?;
        session.set_plan(plan)?;
        Ok(session)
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
        let mut session = self.session(prompt.len() + steps + 1, self.plan)?;
        let seed = session.prefill(prompt)?.token_id;
        let frontier = session.savepoint()?;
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

    fn teacher(&self, id: &str, prompt: &[u32], targets: &[u32]) -> Result<Value> {
        if targets.len() < 2 {
            return Err("teacher needs at least two target tokens".into());
        }
        let ctx = prompt.len() + targets.len() + 1;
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
            return Ok(json!({"id": id, "op": "teacher", "steps": steps}));
        }
        let mut session = self.session(ctx, Plan::EXACT)?;
        session.prefill(prompt)?;
        let mut steps = Vec::with_capacity(targets.len() - 1);
        for (index, pair) in targets.windows(2).enumerate() {
            let depth = prompt.len() + index;
            let (_, stats) = session.dual_decode(pair[0], self.plan, Some(pair[1]))?;
            steps.push(json!({"depth": depth, "stats": stats}));
        }
        Ok(json!({"id": id, "op": "teacher", "steps": steps}))
    }

    fn fr256(&self, id: &str, prompt: &[u32], steps: usize, every: usize) -> Result<Value> {
        if steps == 0 || every == 0 || steps / every > 64 {
            return Err("fr256 needs 1..=64 probes".into());
        }
        let ctx = prompt.len() + 2 * steps + 2;
        let track_state = self.model()?.has_recurrent_state();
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

    fn width(&self, id: &str, prompt: &[u32], steps: usize) -> Result<Value> {
        let context = prompt.len() + steps + 1;
        let mut single = self.session(context, self.plan)?;
        let seed = single.prefill(prompt)?.token_id;
        let alone = Self::observed_run(&mut single, seed, steps)?.into_iter().map(|(t, _)| t).collect::<Vec<_>>();
        drop(single);
        let mut a = self.session(context, self.plan)?;
        let mut b = self.session(context, self.plan)?;
        let seed_a = a.prefill(prompt)?.token_id;
        let seed_b = b.prefill(prompt)?.token_id;
        let (mut lane_a, mut lane_b) = (vec![], vec![]);
        let (mut token_a, mut token_b) = (seed_a, seed_b);
        for step in 0..steps {
            // Alternate slot order so both lanes run in both slots.
            let next = if step % 2 == 0 {
                self.model()?.decode_batch_greedy(&mut [(&mut a, token_a), (&mut b, token_b)])?
            } else {
                let swapped = self.model()?.decode_batch_greedy(&mut [(&mut b, token_b), (&mut a, token_a)])?;
                vec![swapped[1], swapped[0]]
            };
            (token_a, token_b) = (next[0], next[1]);
            lane_a.push(token_a);
            lane_b.push(token_b);
        }
        let divergence = |other: &[u32]| alone.iter().zip(other).position(|(x, y)| x != y);
        Ok(json!({
            "id": id, "op": "width", "steps": steps,
            "seeds_equal": seed == seed_a && seed == seed_b,
            "first_divergence": [divergence(&lane_a), divergence(&lane_b)],
        }))
    }

    fn needles(&self, id: &str, prompt: &[u32], questions: &[Question]) -> Result<Value> {
        let longest = questions.iter().map(|q| q.ids.len() + q.answer.len()).max().unwrap_or(0);
        let mut session = self.session(prompt.len() + longest + 1, self.plan)?;
        session.prefill(prompt)?;
        let frontier = session.savepoint()?;
        let mut hits = Vec::with_capacity(questions.len());
        for question in questions {
            let mut token = session.extend_greedy(&question.ids)?;
            let mut generated = vec![token];
            while generated.len() < question.answer.len() {
                token = session.decode_greedy(token)?;
                generated.push(token);
            }
            hits.push(generated == question.answer);
            session.rollback(frontier)?;
        }
        session.commit(frontier)?;
        Ok(json!({"id": id, "op": "needles", "hits": hits}))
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
        let decode_until_eos = |sess: &mut TextSession<'_>, seed: u32| -> Result<String> {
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
            let run_pass = |plan: Plan| -> Result<Vec<String>> {
                let mut session = self.session(max_len + max_tokens + 4, plan)?;
                session.prefill(shared)?;
                let prefix_frontier = session.savepoint()?;
                let mut outs = Vec::with_capacity(questions.len());
                for full in &full_prompts {
                    let suffix = &full[lcp..];
                    let seed = session.extend_greedy(suffix)?;
                    outs.push(decode_until_eos(&mut session, seed)?);
                    session.rollback(prefix_frontier)?;
                }
                session.commit(prefix_frontier)?;
                Ok(outs)
            };
            let exact_outs = run_pass(Plan::EXACT)?;
            let cand_outs = run_pass(self.plan)?;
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
            let exact_text = decode_until_eos(&mut session, seed)?;
            session.rollback(q_frontier)?;
            session.set_plan(self.plan)?;
            let cand_text = decode_until_eos(&mut session, seed)?;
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
        if !(1..=4).contains(&items.len()) {
            return Err("session_batch requires 1 to 4 items".into());
        }
        let mut prompt_ids = Vec::with_capacity(items.len());
        for item in items {
            let (_, ids) = chat.prompt(&item.prompt, None, 0, thinking).map_err(|e| e.to_string())?;
            prompt_ids.push(ids);
        }

        let run_lanes = |sessions: &mut [TextSession<'_>], seeds: &[u32], plan: Plan| -> Result<Vec<String>> {
            for s in sessions.iter_mut() {
                s.set_plan(plan)?;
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
            let run_pass = |plan: Plan| -> Result<Vec<String>> {
                let mut sessions = Vec::with_capacity(prompt_ids.len());
                let mut seeds = Vec::with_capacity(prompt_ids.len());
                for ids in &prompt_ids {
                    let mut session = self.session(ids.len() + max_tokens + 4, plan)?;
                    let seed = session.prefill(ids)?.token_id;
                    sessions.push(session);
                    seeds.push(seed);
                }
                run_lanes(&mut sessions, &seeds, plan)
            };
            (run_pass(Plan::EXACT)?, run_pass(self.plan)?)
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
            let exact_texts = run_lanes(&mut sessions, &seeds, Plan::EXACT)?;
            for (s, &f) in sessions.iter_mut().zip(&frontiers) {
                s.rollback(f)?;
            }
            let cand_texts = run_lanes(&mut sessions, &seeds, self.plan)?;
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
        if !(1..=4).contains(&lanes.len()) || lanes.iter().any(|l| l.questions.is_empty()) {
            return Err("session_prefix_batch requires 1 to 4 non-empty prefix lanes".into());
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

        let decode_wide = |sessions: &mut [TextSession<'_>], seeds: &[u32], plan: Plan| -> Result<Vec<String>> {
            for s in sessions.iter_mut() {
                s.set_plan(plan)?;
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
            let run_pass = |plan: Plan| -> Result<Vec<Vec<String>>> {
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
                    rounds_out.push(decode_wide(&mut sessions, &seeds, plan)?);
                    for i in 0..n {
                        sessions[i].rollback(prefix_frontiers[i])?;
                    }
                }
                for i in 0..n {
                    sessions[i].commit(prefix_frontiers[i])?;
                }
                Ok(rounds_out)
            };
            let exact_rounds = run_pass(Plan::EXACT)?;
            let cand_rounds = run_pass(self.plan)?;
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
            let exact_texts = decode_wide(&mut sessions, &seeds, Plan::EXACT)?;
            for i in 0..n {
                sessions[i].rollback(q_frontiers[i])?;
            }
            let cand_texts = decode_wide(&mut sessions, &seeds, self.plan)?;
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
        if teacher_steps > 0 && !ids.is_empty() {
            let mut session = self.session(ids.len() + teacher_steps + 2, Plan::EXACT)?;
            let mut tok = session.prefill(&ids)?.token_id;
            targets.push(tok);
            for _ in 1..teacher_steps {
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

fn run() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut model = None;
    let mut plan = None;
    let mut sparse_nax = false;
    let mut cache_gib = 4_u64;
    let mut glm_wired_gib: Option<u64> = None;
    let mut iter = args.iter();
    while let Some(flag) = iter.next() {
        match flag.as_str() {
            "--model" => model = iter.next().map(PathBuf::from),
            "--plan" => {
                let value = iter.next().ok_or("--plan requires a value")?;
                let bits = match value.strip_prefix("0x") {
                    Some(hex) => u32::from_str_radix(hex, 16)?,
                    None => value.parse()?,
                };
                plan = Some(Plan(bits).validate()?);
            }
            "--glm-sparse-nax" => sparse_nax = true,
            "--glm-wired-gib" => {
                glm_wired_gib = Some(iter.next().ok_or("--glm-wired-gib requires a value")?.parse()?);
            }
            "--mlx-cache-gib" => cache_gib = iter.next().ok_or("--mlx-cache-gib requires a value")?.parse()?,
            _ => return Err(format!("unknown option {flag}").into()),
        }
    }
    let (Some(model), Some(plan)) = (model, plan) else {
        return Err("usage: vesperforge-lossy-gate --model PATH --plan BITS".into());
    };
    let _wired = if let Some(gib) = glm_wired_gib {
        let requested = gib.checked_shl(30).ok_or("--glm-wired-gib is too large")?;
        let mut previous = 0;
        if !unsafe { vf_glm_wired_exchange(requested, &mut previous) } {
            return Err("could not apply --glm-wired-gib".into());
        }
        WiredGuard(Some(previous))
    } else {
        WiredGuard(None)
    };
    if !unsafe { vf_bench_set_cache_limit(cache_gib << 30) } {
        return Err("could not set the MLX cache limit".into());
    }
    let chat_opt = chat::Chat::load(&model).ok();
    let gate = Gate {
        model_path: model,
        sparse_nax,
        wired_explicit: glm_wired_gib.is_some(),
        model: OnceCell::new(),
        chat: chat_opt,
        plan,
    };
    let mut output = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let row = match serde_json::from_str::<Probe>(&line) {
            Err(error) => json!({"error": format!("probe: {error}")}),
            Ok(probe) => {
                let started = Instant::now();
                let log_progress = !matches!(probe, Probe::Encode { teacher_steps: 0, .. });
                let (id, result) = match &probe {
                    Probe::Rollback { id, prompt_ids, steps } => (id, gate.rollback(id, prompt_ids, *steps)),
                    Probe::Teacher { id, prompt_ids, targets } => (id, gate.teacher(id, prompt_ids, targets)),
                    Probe::Fr256 { id, prompt_ids, steps, probe_every } => {
                        (id, gate.fr256(id, prompt_ids, *steps, *probe_every))
                    }
                    Probe::Width { id, prompt_ids, steps } => (id, gate.width(id, prompt_ids, *steps)),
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
                result.unwrap_or_else(|error| json!({"id": id, "error": error.to_string()}))
            }
        };
        writeln!(output, "{row}")?;
        output.flush()?;
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("vesperforge-lossy-gate: {error}");
            ExitCode::FAILURE
        }
    }
}
