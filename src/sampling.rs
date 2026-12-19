//! Stateless Philox PRF and device-side Gumbel-max sampling readout.
//!
//! A sampled token depends only on `(seed, abs_pos)` and the logits of that position:
//!
//! * `u(seed, abs_pos, i)` is word 0 of `Philox4x32-10` with counter
//!   `[abs_pos lo, abs_pos hi, i, 0]` and key `[seed lo, seed hi]`, mapped to the open
//!   interval `(0, 1)` as `((w >> 8) + 0.5) * 2^-24`;
//! * the candidate set is the tokens the grammar mask allows, cut by top-k (the k-th largest
//!   logit, ties kept) and top-p (the smallest logit threshold whose candidates hold at
//!   least `top_p` of the softmax mass, with masses in 24-bit fixed point and `top_p` in
//!   20-bit fixed point so the threshold is an exact integer comparison);
//! * the token is `argmax (z_i - z_max) / T - ln(-ln u_i)` over the candidates, ties to the
//!   lower ID (Gumbel-max: an exact draw from the truncated softmax at temperature `T`).
//!
//! No RNG state is carried between steps, so a rollback, an MTP step or a replay on another
//! device draws the same tokens. Thresholds are found by bisection over the monotone `u32`
//! key of the FP32 logit, which is what the Metal readout (`native/sampling_readout.hpp`)
//! does on the device; [`reference_sample`] is the host FP32 reference both are checked
//! against. A temperature of zero is a masked greedy argmax.
//!
//! Positions are `u64`: nothing here limits the context length.

use std::{ffi::c_char, fmt};

use crate::protocol::SamplingSpec;

const PHILOX_M0: u32 = 0xD251_1F53;
const PHILOX_M1: u32 = 0xCD9E_8D57;
const PHILOX_W0: u32 = 0x9E37_79B9;
const PHILOX_W1: u32 = 0xBB67_AE85;

/// Fixed-point scale of one token's softmax mass (`exp(0)` maps to `2^24`).
pub const MASS_ONE: f32 = 16_777_216.0;
/// Fixed-point scale of `top_p`.
pub const TOP_P_ONE: u32 = 1 << 20;

/// `Philox4x32-10` block function.
pub fn philox4x32_10(counter: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    let mut c = counter;
    let mut k = key;
    for round in 0..10 {
        if round > 0 {
            k[0] = k[0].wrapping_add(PHILOX_W0);
            k[1] = k[1].wrapping_add(PHILOX_W1);
        }
        let p0 = u64::from(PHILOX_M0) * u64::from(c[0]);
        let p1 = u64::from(PHILOX_M1) * u64::from(c[2]);
        let (hi0, lo0) = ((p0 >> 32) as u32, p0 as u32);
        let (hi1, lo1) = ((p1 >> 32) as u32, p1 as u32);
        c = [hi1 ^ c[1] ^ k[0], lo1, hi0 ^ c[3] ^ k[1], lo0];
    }
    c
}

/// Uniform `(0, 1)` draw keyed by `(seed, abs_pos, vocab_idx)`.
pub fn uniform(seed: u64, abs_pos: u64, vocab_idx: u32) -> f32 {
    let word = philox4x32_10(
        [abs_pos as u32, (abs_pos >> 32) as u32, vocab_idx, 0],
        [seed as u32, (seed >> 32) as u32],
    )[0];
    ((word >> 8) as f32 + 0.5) * (1.0 / MASS_ONE)
}

/// Monotone `u32` key of an FP32 value (`a < b` implies `key(a) < key(b)`; `-0 < +0`).
pub fn order_key(value: f32) -> u32 {
    let bits = value.to_bits();
    if bits & 0x8000_0000 != 0 { !bits } else { bits | 0x8000_0000 }
}

/// One lane's sampling parameters, shared with `vf::sampling::Params` (40 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleParams {
    pub seed: u64,
    /// Absolute position of the token being drawn (the row that produced the logits + 1).
    pub abs_pos: u64,
    /// `<= 0`: masked greedy argmax.
    pub temperature: f32,
    /// `top_p` in 20-bit fixed point, `1..=2^20` (`2^20` disables the cut).
    pub top_p_q20: u32,
    /// `0` disables the cut.
    pub top_k: u32,
    /// Bit 0: a mask is attached. Bit 1: a seen-output bitmap is attached.
    pub flags: u32,
    /// Additive penalty subtracted from logits of committed output tokens present in `seen`.
    pub presence_penalty: f32,
    /// Explicit zero padding to keep the C ABI struct 40 bytes.
    pub padding: u32,
}

pub const FLAG_MASK: u32 = 1;
pub const FLAG_SEEN: u32 = 1 << 1;

impl SampleParams {
    pub fn new(spec: &SamplingSpec, abs_pos: u64) -> Self {
        Self {
            seed: spec.seed,
            abs_pos,
            temperature: spec.temperature,
            top_p_q20: quantize_top_p(spec.top_p),
            top_k: spec.top_k.unwrap_or(0),
            flags: 0,
            presence_penalty: spec.presence_penalty,
            padding: 0,
        }
    }

    pub fn greedy(&self) -> bool {
        !(self.temperature > 0.0)
    }
}

/// `top_p` in 20-bit fixed point, clamped to `1..=2^20`; NaN and `>= 1` disable the cut.
pub fn quantize_top_p(top_p: f32) -> u32 {
    if !(top_p < 1.0) {
        return TOP_P_ONE;
    }
    ((top_p as f64 * f64::from(TOP_P_ONE)).round() as u32).clamp(1, TOP_P_ONE)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SampleError(pub String);

impl fmt::Display for SampleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SampleError {}

fn allowed(mask: Option<&[u32]>, id: usize) -> bool {
    mask.is_none_or(|words| words.get(id >> 5).is_some_and(|w| (w >> (id & 31)) & 1 != 0))
}

fn is_seen(seen: Option<&[u32]>, id: usize) -> bool {
    seen.is_some_and(|words| words.get(id >> 5).is_some_and(|w| (w >> (id & 31)) & 1 != 0))
}

fn adjusted_logit(raw: f32, seen: Option<&[u32]>, presence_penalty: f32, id: usize) -> f32 {
    if is_seen(seen, id) { raw - presence_penalty } else { raw }
}

/// Fixed-point mass `round(exp((z - z_max) / T) * 2^24)`.
pub fn fixed_mass(z: f32, z_max: f32, temperature: f32) -> u64 {
    (((z - z_max) / temperature).exp() * MASS_ONE + 0.5) as u64
}

/// Perturbed score `(z - z_max) / T - ln(-ln u)`.
pub fn gumbel_score(z: f32, z_max: f32, temperature: f32, u: f32) -> f32 {
    (z - z_max) / temperature - (-u.ln()).ln()
}

/// Largest `t` in `lo..=hi` with `pred(t)`, given `pred(lo)` and monotone `pred`.
fn bisect(mut lo: u32, mut hi: u32, mut pred: impl FnMut(u32) -> bool) -> u32 {
    while lo < hi {
        let mid = lo + ((u64::from(hi - lo) + 1) >> 1) as u32;
        if pred(mid) { lo = mid } else { hi = mid - 1 }
    }
    lo
}

/// Host FP32 reference of the device readout. `mask` holds `ceil(V / 32)` words (bit
/// `i & 31` of word `i >> 5` allows token `i`). `seen` holds `ceil(V / 32)` words for
/// committed output tokens subject to `presence_penalty`. Non-finite allowed logits and an
/// empty candidate set are errors.
pub fn reference_sample(
    logits: &[f32],
    params: &SampleParams,
    mask: Option<&[u32]>,
    seen: Option<&[u32]>,
) -> Result<u32, SampleError> {
    let mask = if params.flags & FLAG_MASK != 0 { mask } else { None };
    let words = logits.len().div_ceil(32);
    let seen = if params.flags & FLAG_SEEN != 0 {
        let Some(seen_words) = seen else {
            return Err(SampleError("FLAG_SEEN requires a seen bitmap".into()));
        };
        if seen_words.len() != words {
            return Err(SampleError(format!(
                "seen bitmap has {} words, expected {words}",
                seen_words.len()
            )));
        }
        (params.presence_penalty != 0.0).then_some(seen_words)
    } else {
        None
    };
    if seen.is_some() && !params.presence_penalty.is_finite() {
        return Err(SampleError("non-finite presence_penalty".into()));
    }
    let penalty = params.presence_penalty;
    let mut best: Option<(usize, f32)> = None;
    let mut count = 0u64;
    for (i, &raw) in logits.iter().enumerate() {
        if !allowed(mask, i) {
            continue;
        }
        if !raw.is_finite() {
            return Err(SampleError("non-finite logit".into()));
        }
        let z = adjusted_logit(raw, seen, penalty, i);
        if !z.is_finite() {
            return Err(SampleError("non-finite logit".into()));
        }
        count += 1;
        if best.is_none_or(|(_, m)| z > m) {
            best = Some((i, z));
        }
    }
    let Some((argmax, z_max)) = best else {
        return Err(SampleError("the mask allows no token".into()));
    };
    if params.greedy() {
        return Ok(argmax as u32);
    }
    let t = params.temperature;
    let candidates = |threshold: u32| {
        logits.iter().enumerate().filter_map(move |(i, &raw)| {
            if !allowed(mask, i) {
                return None;
            }
            let z = adjusted_logit(raw, seen, penalty, i);
            (order_key(z) >= threshold).then_some((i, z))
        })
    };
    let top = order_key(z_max);
    let mut threshold = 0;
    if params.top_k > 0 && u64::from(params.top_k) < count {
        let k = u64::from(params.top_k);
        threshold = bisect(0, top, |key| candidates(key).count() as u64 >= k);
    }
    if params.top_p_q20 < TOP_P_ONE {
        let mass = |key: u32| -> u64 { candidates(key).map(|(_, z)| fixed_mass(z, z_max, t)).sum() };
        let total = u128::from(mass(threshold)) * u128::from(params.top_p_q20);
        threshold = bisect(threshold, top, |key| u128::from(mass(key)) * u128::from(TOP_P_ONE) >= total);
    }
    let mut pick: Option<(usize, f32)> = None;
    for (i, z) in candidates(threshold) {
        let score = gumbel_score(z, z_max, t, uniform(params.seed, params.abs_pos, i as u32));
        if pick.is_none_or(|(_, s)| score > s) {
            pick = Some((i, score));
        }
    }
    Ok(pick.expect("the top logit is a candidate").0 as u32)
}

unsafe extern "C" {
    fn vf_sample_scores_f32(
        scores: *const f32,
        vocab: usize,
        params: *const SampleParams,
        mask: *const u32,
        words: usize,
        seen: *const u32,
        seen_words: usize,
        token: *mut u32,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
}

/// Run the device readout on a host FP32 row (tests and host-logit callers).
pub fn device_sample(
    scores: &[f32],
    params: &SampleParams,
    mask: Option<&[u32]>,
    seen: Option<&[u32]>,
) -> Result<u32, SampleError> {
    let words = scores.len().div_ceil(32);
    if let Some(mask) = mask
        && mask.len() != words
    {
        return Err(SampleError(format!("mask has {} words, expected {words}", mask.len())));
    }
    if params.flags & FLAG_SEEN != 0 {
        match seen {
            None => return Err(SampleError("FLAG_SEEN requires a seen bitmap".into())),
            Some(s) if s.len() != words => {
                return Err(SampleError(format!("seen bitmap has {} words, expected {words}", s.len())));
            }
            Some(_) => {}
        }
    } else if let Some(seen) = seen
        && seen.len() != words
    {
        return Err(SampleError(format!("seen bitmap has {} words, expected {words}", seen.len())));
    }
    let mut params = *params;
    if mask.is_none() {
        params.flags &= !FLAG_MASK;
    }
    let mut token = 0;
    let mut error = [0 as c_char; 512];
    let status = unsafe {
        vf_sample_scores_f32(
            scores.as_ptr(),
            scores.len(),
            &params,
            mask.map_or(std::ptr::null(), <[u32]>::as_ptr),
            mask.map_or(0, <[u32]>::len),
            seen.map_or(std::ptr::null(), <[u32]>::as_ptr),
            seen.map_or(0, <[u32]>::len),
            &mut token,
            error.as_mut_ptr(),
            error.len(),
        )
    };
    if status != 0 {
        let message = unsafe { std::ffi::CStr::from_ptr(error.as_ptr()) };
        return Err(SampleError(message.to_string_lossy().into_owned()));
    }
    Ok(token)
}

/// Why a lane stops after a token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// An EOS or `stop_token_ids` entry (not part of the output).
    Token(u32),
    MaxOutputTokens,
}

/// Request-level stop rules. `terminal_ids` is what an MTP verification must treat as the
/// last committed row (the native step rolls back to `S1` when row 0 produces one).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StopRules {
    pub eos: Vec<u32>,
    pub stop_token_ids: Vec<u32>,
    pub ignore_eos: bool,
    pub max_output_tokens: Option<u64>,
}

impl StopRules {
    pub fn from_spec(spec: &SamplingSpec, eos: &[u32]) -> Self {
        Self {
            eos: eos.to_vec(),
            stop_token_ids: spec.stop_token_ids.clone(),
            ignore_eos: spec.ignore_eos,
            max_output_tokens: spec.max_output_tokens,
        }
    }

    /// IDs after which generation ends on the spot.
    pub fn terminal_ids(&self) -> Vec<u32> {
        let mut ids = self.stop_token_ids.clone();
        if !self.ignore_eos {
            ids.extend(&self.eos);
        }
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    /// `produced` counts output tokens before `token`.
    pub fn check(&self, token: u32, produced: u64) -> Option<Stop> {
        if self.stop_token_ids.contains(&token) || (!self.ignore_eos && self.eos.contains(&token)) {
            return Some(Stop::Token(token));
        }
        self.max_output_tokens.is_some_and(|limit| produced + 1 >= limit).then_some(Stop::MaxOutputTokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn philox_known_answers() {
        assert_eq!(philox4x32_10([0; 4], [0; 2]), [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]);
        assert_eq!(
            philox4x32_10([u32::MAX; 4], [u32::MAX; 2]),
            [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd]
        );
        assert_eq!(
            philox4x32_10([0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344], [0xa409_3822, 0x299f_31d0]),
            [0xd16c_fe09, 0x94fd_cceb, 0x5001_e420, 0x2412_6ea1]
        );
    }

    #[test]
    fn order_key_is_monotone() {
        let values = [f32::NEG_INFINITY, -3.5, -1e-30, -0.0, 0.0, 1e-30, 2.0, f32::INFINITY];
        for pair in values.windows(2) {
            assert!(order_key(pair[0]) < order_key(pair[1]), "{pair:?}");
        }
    }

    #[test]
    fn sample_params_abi_layout() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<SampleParams>(), 40);
        assert_eq!(align_of::<SampleParams>(), 8);
        assert_eq!(offset_of!(SampleParams, seed), 0);
        assert_eq!(offset_of!(SampleParams, abs_pos), 8);
        assert_eq!(offset_of!(SampleParams, temperature), 16);
        assert_eq!(offset_of!(SampleParams, top_p_q20), 20);
        assert_eq!(offset_of!(SampleParams, top_k), 24);
        assert_eq!(offset_of!(SampleParams, flags), 28);
        assert_eq!(offset_of!(SampleParams, presence_penalty), 32);
        assert_eq!(offset_of!(SampleParams, padding), 36);
    }

    #[test]
    fn greedy_and_mask() {
        let logits = [0.5, 3.0, 3.0, -1.0];
        let mut p = SampleParams {
            seed: 1,
            abs_pos: 9,
            temperature: 0.0,
            top_p_q20: TOP_P_ONE,
            top_k: 0,
            flags: 0,
            presence_penalty: 0.0,
            padding: 0,
        };
        assert_eq!(reference_sample(&logits, &p, None, None), Ok(1));
        p.flags = FLAG_MASK;
        assert_eq!(reference_sample(&logits, &p, Some(&[0b1001]), None), Ok(0));
        assert!(reference_sample(&logits, &p, Some(&[0]), None).is_err());
    }

    #[test]
    fn presence_penalty_adjusts_greedy_and_sampled_logits() {
        let logits = [0.5, 3.0, 2.2, -1.0];
        let mut p = SampleParams::new(
            &SamplingSpec { presence_penalty: 1.5, ..SamplingSpec::default() },
            4,
        );
        // Without FLAG_SEEN, token 1 still wins.
        assert_eq!(reference_sample(&logits, &p, None, None), Ok(1));
        // FLAG_SEEN without a bitmap or with wrong length is rejected on both host and device.
        p.flags = FLAG_SEEN;
        assert!(reference_sample(&logits, &p, None, None).is_err());
        assert!(reference_sample(&logits, &p, None, Some(&[0, 0])).is_err());
        assert!(device_sample(&logits, &p, None, None).is_err());
        assert!(device_sample(&logits, &p, None, Some(&[0, 0])).is_err());
        // With token 1 marked seen, logit 1 drops from 3.0 to 1.5 so token 2 (2.2) wins.
        assert_eq!(reference_sample(&logits, &p, None, Some(&[0b0010])), Ok(2));
        // Negative penalty boosts seen token 0 (0.5 - (-3.0) = 3.5 > 3.0).
        p.presence_penalty = -3.0;
        assert_eq!(reference_sample(&logits, &p, None, Some(&[0b0001])), Ok(0));
        // Device parity with positive/negative penalty and mask.
        p.presence_penalty = 1.5;
        p.flags = FLAG_MASK | FLAG_SEEN;
        let mask = [0b1111u32];
        let seen = [0b0010u32];
        assert_eq!(device_sample(&logits, &p, Some(&mask), Some(&seen)), Ok(2));
        let mut sampled = SampleParams::new(
            &SamplingSpec { temperature: 0.8, top_p: 0.9, top_k: Some(3), presence_penalty: 1.25, seed: 17, ..SamplingSpec::default() },
            11,
        );
        sampled.flags = FLAG_MASK | FLAG_SEEN;
        let want = reference_sample(&logits, &sampled, Some(&mask), Some(&seen)).unwrap();
        assert_eq!(device_sample(&logits, &sampled, Some(&mask), Some(&seen)), Ok(want));
    }

    #[test]
    fn top_k_one_is_greedy_and_cuts_hold() {
        let logits: Vec<f32> = (0..1000).map(|i| ((i * 37) % 101) as f32 * 0.05).collect();
        let greedy = reference_sample(
            &logits,
            &SampleParams {
                seed: 0,
                abs_pos: 0,
                temperature: 0.0,
                top_p_q20: TOP_P_ONE,
                top_k: 0,
                flags: 0,
                presence_penalty: 0.0,
                padding: 0,
            },
            None,
            None,
        )
        .unwrap();
        for pos in 0..200u64 {
            let p = SampleParams {
                seed: 7,
                abs_pos: pos,
                temperature: 1.3,
                top_p_q20: TOP_P_ONE,
                top_k: 1,
                flags: 0,
                presence_penalty: 0.0,
                padding: 0,
            };
            // Ties at the top logit stay in the set; all of them carry the top value.
            let pick = reference_sample(&logits, &p, None, None).unwrap();
            assert_eq!(logits[pick as usize], logits[greedy as usize]);
            let p = SampleParams { top_k: 3, top_p_q20: quantize_top_p(0.5), ..p };
            let pick = reference_sample(&logits, &p, None, None).unwrap() as usize;
            let mut sorted = logits.clone();
            sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
            assert!(logits[pick] >= sorted[2]);
        }
    }

    #[test]
    fn draws_follow_the_softmax() {
        // Two tokens with logits 0 and ln 3 at T = 1: P(1) = 0.75.
        let logits = [0.0, 3f32.ln()];
        let n = 20_000u64;
        let ones = (0..n)
            .filter(|&pos| {
                let p = SampleParams {
                    seed: 99,
                    abs_pos: pos,
                    temperature: 1.0,
                    top_p_q20: TOP_P_ONE,
                    top_k: 0,
                    flags: 0,
                    presence_penalty: 0.0,
                    padding: 0,
                };
                reference_sample(&logits, &p, None, None).unwrap() == 1
            })
            .count() as f64;
        let rate = ones / n as f64;
        assert!((rate - 0.75).abs() < 0.015, "rate {rate}");
    }

    #[test]
    fn stop_rules() {
        let rules = StopRules { eos: vec![2], stop_token_ids: vec![7], ignore_eos: false, max_output_tokens: Some(3) };
        assert_eq!(rules.check(2, 0), Some(Stop::Token(2)));
        assert_eq!(rules.check(7, 0), Some(Stop::Token(7)));
        assert_eq!(rules.check(5, 1), None);
        assert_eq!(rules.check(5, 2), Some(Stop::MaxOutputTokens));
        assert_eq!(rules.terminal_ids(), vec![2, 7]);
        let rules = StopRules { ignore_eos: true, ..rules };
        assert_eq!(rules.check(2, 0), None);
        assert_eq!(rules.terminal_ids(), vec![7]);
    }
}
