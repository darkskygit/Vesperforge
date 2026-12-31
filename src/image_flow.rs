//! Static-shift flow-matching schedules and Euler / ER-SDE-3 samplers.
//! Numerical references: huggingface/diffusers FlowMatchEulerDiscreteScheduler
//! (Apache-2.0), filipstrand/mflux AnimaScheduler / AnimaErSdeSampler (MIT),
//! and ER-SDE-Solver-3 (arXiv:2309.06169).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlowSchedule {
    Simple,
    Linspace,
}

impl FlowSchedule {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "simple" => Ok(Self::Simple),
            "linspace" => Ok(Self::Linspace),
            _ => Err(format!(
                "unknown flow schedule '{raw}' (expected simple or linspace)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Simple => "simple",
            Self::Linspace => "linspace",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlowSampler {
    Euler,
    ErSde3,
}

impl FlowSampler {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "euler" => Ok(Self::Euler),
            "er_sde" | "er-sde" | "er_sde_3" | "er-sde-3" | "ersde3" => Ok(Self::ErSde3),
            _ => Err(format!("unknown flow sampler '{raw}' (expected euler or er_sde)")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Euler => "euler",
            Self::ErSde3 => "er_sde",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ErSde3Coeffs {
    pub x_scale: f32,
    pub d0_scale: f32,
    pub d1_scale: f32,
    pub d2_scale: f32,
    pub noise_scale: f32,
}

const SIMPLE_TRAIN_STEPS: usize = 1000;
const ER_SDE_INTEGRATION_POINTS: usize = 200;
const ER_SDE_MAX_SIGMA: f64 = 1.0 - 1.0e-5;

pub const KREA2_BASE_SEQ_LEN: usize = 256;
pub const KREA2_MAX_SEQ_LEN: usize = 6400;
pub const KREA2_BASE_SHIFT: f32 = 0.5;
pub const KREA2_MAX_SHIFT: f32 = 1.15;
pub const KREA2_TURBO_MU: f32 = 1.15;

/// Computes the Krea 2 resolution-dependent log-shift `mu`, clamped to `[0.5, 1.15]`.
pub fn krea2_dynamic_mu(patch_count: usize, max_image_seq_len: usize) -> f32 {
    if patch_count <= KREA2_BASE_SEQ_LEN {
        return KREA2_BASE_SHIFT;
    }
    if max_image_seq_len <= KREA2_BASE_SEQ_LEN || patch_count >= max_image_seq_len {
        return KREA2_MAX_SHIFT;
    }
    let span = (max_image_seq_len - KREA2_BASE_SEQ_LEN) as f64;
    let offset = (patch_count - KREA2_BASE_SEQ_LEN) as f64;
    let mu = 0.5f64 + ((1.15f64 - 0.5f64) / span) * offset;
    (mu as f32).clamp(KREA2_BASE_SHIFT, KREA2_MAX_SHIFT)
}

/// Computes Krea 2 shifted flow sigmas using `shift = exp(mu)` on the linspace grid.
pub fn krea2_sigmas(steps: usize, mu: f32) -> Result<Vec<f32>, String> {
    if !mu.is_finite() {
        return Err(format!("mu must be finite, got {mu}"));
    }
    static_shift_sigmas(steps, mu.exp(), FlowSchedule::Linspace)
}

#[inline]
fn apply_static_shift_f32(t: f32, shift: f32) -> f32 {
    (shift * t) / (1.0f32 + (shift - 1.0f32) * t)
}

/// Computes `steps + 1` static-shifted flow sigmas ending at `0.0`.
pub fn static_shift_sigmas(
    steps: usize,
    shift: f32,
    schedule: FlowSchedule,
) -> Result<Vec<f32>, String> {
    if steps == 0 {
        return Err("steps must be >= 1".to_string());
    }
    if !shift.is_finite() || shift <= 0.0 {
        return Err(format!("shift must be finite and positive, got {shift}"));
    }

    let mut sigmas = Vec::with_capacity(steps + 1);
    match schedule {
        FlowSchedule::Linspace => {
            if steps == 1 {
                sigmas.push(apply_static_shift_f32(1.0, shift));
            } else {
                let start = 1.0f64;
                let end = 1.0f64 / (steps as f64);
                let denom = (steps - 1) as f64;
                for i in 0..steps {
                    let t = (start + (i as f64) * (end - start) / denom) as f32;
                    sigmas.push(apply_static_shift_f32(t, shift));
                }
            }
        }
        FlowSchedule::Simple => {
            if steps > SIMPLE_TRAIN_STEPS {
                return Err(format!(
                    "simple schedule supports at most {SIMPLE_TRAIN_STEPS} steps, got {steps}"
                ));
            }
            let stride = (SIMPLE_TRAIN_STEPS as f64) / (steps as f64);
            for i in 0..steps {
                let offset = ((i as f64) * stride) as usize;
                let t = ((SIMPLE_TRAIN_STEPS - offset) as f32) / (SIMPLE_TRAIN_STEPS as f32);
                sigmas.push(apply_static_shift_f32(t, shift));
            }
        }
    }
    sigmas.push(0.0);
    Ok(sigmas)
}

#[inline]
fn clamp_er_sde_sigma(sigma: f32) -> f64 {
    let s = f64::from(sigma);
    if s >= ER_SDE_MAX_SIGMA {
        ER_SDE_MAX_SIGMA
    } else {
        s
    }
}

#[inline]
fn er_sde_noise_scaler(lam: f64) -> f64 {
    lam * (lam.powf(0.3).exp() + 10.0)
}

/// Computes ER-SDE-3 step coefficients under `g(lam) = lam * (exp(lam^0.3) + 10)`:
/// `x_next = x_scale * x + d0_scale * d0 + d1_scale * d1 + d2_scale * d2 + noise_scale * z`,
/// where `prev_sigmas` is ordered most-recent-first (`[sigma_{i-1}, sigma_{i-2}]`)
/// and `z ~ N(0, I)` preserves the exact Rectified Flow marginal variance.
pub fn er_sde3_step_coeffs(sigma: f32, sigma_next: f32, prev_sigmas: &[f32]) -> ErSde3Coeffs {
    if sigma_next <= 0.0 {
        return ErSde3Coeffs {
            x_scale: 0.0,
            d0_scale: 1.0,
            d1_scale: 0.0,
            d2_scale: 0.0,
            noise_scale: 0.0,
        };
    }

    let s = clamp_er_sde_sigma(sigma);
    let t = clamp_er_sde_sigma(sigma_next);
    let alpha_s = 1.0 - s;
    let alpha_t = 1.0 - t;
    let ls = s / alpha_s;
    let lt = t / alpha_t;

    let g_ls = er_sde_noise_scaler(ls);
    let g_lt = er_sde_noise_scaler(lt);
    let r = g_lt / g_ls;

    let x_scale = (alpha_t / alpha_s) * r;
    let noise_var = (lt * lt - (ls * r) * (ls * r)).max(0.0);
    let noise_scale = alpha_t * noise_var.sqrt();
    let base_d0 = alpha_t * (1.0 - r);
    let mut d0_scale = base_d0;
    let mut d1_scale = 0.0f64;
    let mut d2_scale = 0.0f64;

    if let Some(&s1_raw) = prev_sigmas.first() {
        let s1 = clamp_er_sde_sigma(s1_raw);
        let l1 = s1 / (1.0 - s1);
        let dl1 = ls - l1;
        if dl1.abs() > 1.0e-12 {
            let dt = lt - ls;
            let step_size = -dt / (ER_SDE_INTEGRATION_POINTS as f64);
            let mut sum_s = 0.0f64;
            let mut sum_su = 0.0f64;
            for k in 0..=ER_SDE_INTEGRATION_POINTS {
                let weight = if k == 0 || k == ER_SDE_INTEGRATION_POINTS {
                    1.0
                } else if k % 2 == 1 {
                    4.0
                } else {
                    2.0
                };
                let pos = lt + (k as f64) * step_size;
                let inv_g = 1.0 / er_sde_noise_scaler(pos);
                sum_s += weight * inv_g;
                sum_su += weight * (pos - ls) * inv_g;
            }
            let integral_s = sum_s * (step_size / 3.0);
            let integral_su = sum_su * (step_size / 3.0);

            let k1 = alpha_t * (dt + integral_s * g_lt);
            let k2 = alpha_t * (0.5 * dt * dt + integral_su * g_lt);

            let mut w1 = k1 / dl1;
            let mut w2 = 0.0f64;
            if let Some(&s2_raw) = prev_sigmas.get(1) {
                let s2 = clamp_er_sde_sigma(s2_raw);
                let l2 = s2 / (1.0 - s2);
                let dl2 = ls - l2;
                let dl12 = l1 - l2;
                if dl2.abs() > 1.0e-12 && dl12.abs() > 1.0e-12 {
                    let b = k2 / (0.5 * dl2);
                    w1 += b / dl1;
                    w2 = b / dl12;
                }
            }

            d0_scale = base_d0 + w1;
            d1_scale = -(w1 + w2);
            d2_scale = w2;
        }
    }

    ErSde3Coeffs {
        x_scale: x_scale as f32,
        d0_scale: d0_scale as f32,
        d1_scale: d1_scale as f32,
        d2_scale: d2_scale as f32,
        noise_scale: noise_scale as f32,
    }
}

/// CPU scalar helper applying precomputed ER-SDE-3 coefficients to `x`,
/// current `denoised`, and `prev_denoised` (most-recent-first).
#[cfg(test)]
fn er_sde3_step_f32(
    x: f32,
    denoised: f32,
    prev_denoised: &[f32],
    coeffs: ErSde3Coeffs,
) -> f32 {
    let d1 = prev_denoised.first().copied().unwrap_or(0.0);
    let d2 = prev_denoised.get(1).copied().unwrap_or(0.0);
    coeffs.x_scale * x
        + coeffs.d0_scale * denoised
        + coeffs.d1_scale * d1
        + coeffs.d2_scale * d2
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_f32_bits_eq(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (idx, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "mismatch at index {idx}: actual={a} (0x{:08x}) expected={e} (0x{:08x})",
                a.to_bits(),
                e.to_bits()
            );
        }
    }

    #[test]
    fn sampler_parse_accepts_canonical_and_rejects_unknown() {
        assert_eq!(FlowSampler::parse("euler").unwrap(), FlowSampler::Euler);
        assert_eq!(FlowSampler::parse("Euler").unwrap(), FlowSampler::Euler);
        assert_eq!(FlowSampler::parse("er_sde").unwrap(), FlowSampler::ErSde3);
        assert_eq!(FlowSampler::parse("er-sde-3").unwrap(), FlowSampler::ErSde3);
        assert_eq!(FlowSampler::parse("ErSde3").unwrap(), FlowSampler::ErSde3);
        assert!(FlowSampler::parse("unipc").is_err());
        assert!(FlowSampler::parse("").is_err());
    }

    #[test]
    fn static_shift_validation_rejects_bad_args() {
        assert!(static_shift_sigmas(0, 3.0, FlowSchedule::Linspace).is_err());
        assert!(static_shift_sigmas(0, 3.0, FlowSchedule::Simple).is_err());
        assert!(static_shift_sigmas(10, 0.0, FlowSchedule::Linspace).is_err());
        assert!(static_shift_sigmas(10, -1.0, FlowSchedule::Simple).is_err());
        assert!(static_shift_sigmas(10, f32::NAN, FlowSchedule::Linspace).is_err());
        assert!(static_shift_sigmas(10, f32::INFINITY, FlowSchedule::Simple).is_err());
        assert!(static_shift_sigmas(1001, 3.0, FlowSchedule::Simple).is_err());
    }

    #[test]
    fn static_shift_linspace_golden_bytes() {
        let s1 = static_shift_sigmas(1, 3.0, FlowSchedule::Linspace).unwrap();
        assert_f32_bits_eq(&s1, &[1.0, 0.0]);

        let s2 = static_shift_sigmas(2, 3.0, FlowSchedule::Linspace).unwrap();
        assert_f32_bits_eq(&s2, &[1.0, 0.75, 0.0]);

        let s8 = static_shift_sigmas(8, 3.0, FlowSchedule::Linspace).unwrap();
        let ref_s8: Vec<f32> = (0..8)
            .map(|i| {
                let t = (1.0f64 + (i as f64) * (0.125 - 1.0) / 7.0) as f32;
                (3.0f32 * t) / (1.0f32 + 2.0f32 * t)
            })
            .chain(std::iter::once(0.0))
            .collect();
        assert_f32_bits_eq(&s8, &ref_s8);
        assert_eq!(s8[0], 1.0);
        assert_eq!(s8[2].to_bits(), 0x3f666666);
        assert_eq!(s8[3].to_bits(), 0x3f555555);
        assert_eq!(s8[4], 0.75);
        assert_eq!(s8[6], 0.5);
        assert_eq!(s8[7].to_bits(), 0x3e99999a);
        assert_eq!(s8[8], 0.0);
    }

    #[test]
    fn static_shift_simple_golden_bytes_and_divisor_parity() {
        let s1 = static_shift_sigmas(1, 3.0, FlowSchedule::Simple).unwrap();
        assert_f32_bits_eq(&s1, &[1.0, 0.0]);

        for steps in [10usize, 20, 25, 50] {
            let lin = static_shift_sigmas(steps, 3.0, FlowSchedule::Linspace).unwrap();
            let smp = static_shift_sigmas(steps, 3.0, FlowSchedule::Simple).unwrap();
            assert_eq!(lin.len(), smp.len());
            for (a, b) in lin.iter().zip(smp.iter()) {
                assert!((a - b).abs() <= 1.0e-6, "steps={steps}: lin={a} simple={b}");
            }
        }

        // At 30 steps, 1000-grid truncation diverges slightly from continuous linspace.
        let lin30 = static_shift_sigmas(30, 3.0, FlowSchedule::Linspace).unwrap();
        let smp30 = static_shift_sigmas(30, 3.0, FlowSchedule::Simple).unwrap();
        let max_diff = lin30
            .iter()
            .zip(smp30.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff > 1.0e-4 && max_diff < 5.0e-3);

        // Verify exact bits against discrete 1000-grid table at 8 steps.
        let smp8 = static_shift_sigmas(8, 3.0, FlowSchedule::Simple).unwrap();
        assert_eq!(smp8[0], 1.0);
        assert_eq!(smp8[4], 0.75);
        assert_eq!(smp8[6], 0.5);
        assert_eq!(smp8[7].to_bits(), 0x3e99999a);
        assert_eq!(smp8[8], 0.0);
    }

    #[test]
    fn euler_step_matches_linear_flow() {
        let sigmas = static_shift_sigmas(4, 3.0, FlowSchedule::Linspace).unwrap();
        let x0_true = 2.5f32;
        let eps = -1.25f32;
        let mut x = eps;
        for w in sigmas.windows(2) {
            let s = w[0];
            let sn = w[1];
            let v = eps - x0_true;
            x += (sn - s) * v;
        }
        assert!((x - x0_true).abs() < 1.0e-6);
    }

    #[test]
    fn er_sde3_terminal_step_returns_exact_denoised() {
        let coeffs = er_sde3_step_coeffs(0.15, 0.0, &[0.3, 0.5]);
        assert_eq!(coeffs.x_scale, 0.0);
        assert_eq!(coeffs.d0_scale, 1.0);
        assert_eq!(coeffs.d1_scale, 0.0);
        assert_eq!(coeffs.d2_scale, 0.0);
        assert_eq!(coeffs.noise_scale, 0.0);
        let out = er_sde3_step_f32(1.23, 4.56, &[7.89, -2.0], coeffs);
        assert_eq!(out, 4.56);
    }

    #[test]
    fn er_sde3_preserves_rectified_flow_marginal_mean_and_variance() {
        for schedule in [FlowSchedule::Simple, FlowSchedule::Linspace] {
            let sigmas = static_shift_sigmas(30, 3.0, schedule).unwrap();
            let mut prev: Vec<f32> = Vec::new();
            for i in 0..30 {
                let s = sigmas[i];
                let sn = sigmas[i + 1];
                let c = er_sde3_step_coeffs(s, sn, &prev);
                assert!(
                    c.x_scale.is_finite()
                        && c.d0_scale.is_finite()
                        && c.d1_scale.is_finite()
                        && c.d2_scale.is_finite()
                        && c.noise_scale.is_finite()
                        && c.noise_scale >= 0.0,
                    "non-finite ER-SDE-3 coeff at step {i}: {c:?}"
                );
                let s_eff = s.min((1.0 - 1.0e-5) as f32);
                let sn_eff = if sn <= 0.0 { 0.0 } else { sn };
                // Marginal noise std conservation: hypot(x_scale * sigma, noise_scale) == sigma_next
                let std_next = f64::from(c.x_scale * s_eff).hypot(f64::from(c.noise_scale));
                assert!(
                    (std_next - f64::from(sn_eff)).abs() < 1.0e-5,
                    "step {i} ({s}->{sn}): std_next={std_next} vs sigma_next={sn_eff}"
                );
                // Marginal signal mean conservation for constant x0: x_scale*(1-s) + d0 + d1 + d2 == 1-sn
                let signal_weight = f64::from(c.x_scale) * (1.0 - f64::from(s_eff))
                    + f64::from(c.d0_scale)
                    + f64::from(c.d1_scale)
                    + f64::from(c.d2_scale);
                assert!(
                    (signal_weight - (1.0 - f64::from(sn_eff))).abs() < 1.0e-5,
                    "step {i} ({s}->{sn}): signal_weight={signal_weight} vs 1-sn={}",
                    1.0 - f64::from(sn_eff)
                );
                prev.insert(0, s);
                if prev.len() > 2 {
                    prev.pop();
                }
            }
        }
    }

    #[test]
    fn er_sde3_beats_euler_on_stiff_ode() {
        // Stiff ER-SDE drift ODE in (alpha, lambda) coordinates:
        // dy/dlambda = (g'(lambda) / g(lambda)) * (y - d(lambda)), y = x / (1 - sigma).
        let g_prime_over_g = |lam: f64| -> f64 {
            let e = lam.powf(0.3).exp();
            1.0 / lam + (0.3 * lam.powf(-0.7) * e) / (e + 10.0)
        };
        let d_fn = |lam: f64| -> f64 { 1.5 + 0.4 * (0.5 * lam).sin() + 0.08 * lam };
        let rhs_x = |x: f64, sigma: f64| -> f64 {
            let lam = sigma / (1.0 - sigma);
            let y = x / (1.0 - sigma);
            let dydl = g_prime_over_g(lam) * (y - d_fn(lam));
            -y + dydl / (1.0 - sigma)
        };
        let rk4_truth = |x0: f64, s0: f64, s1: f64| -> f64 {
            let steps = 4000usize;
            let h = (s1 - s0) / (steps as f64);
            let mut x = x0;
            let mut s = s0;
            for _ in 0..steps {
                let k1 = rhs_x(x, s);
                let k2 = rhs_x(x + 0.5 * h * k1, s + 0.5 * h);
                let k3 = rhs_x(x + 0.5 * h * k2, s + 0.5 * h);
                let k4 = rhs_x(x + h * k3, s + h);
                x += (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
                s += h;
            }
            x
        };

        // Also check sigma=1.0 start produces finite coefficients without division by zero.
        let c0 = er_sde3_step_coeffs(1.0, 0.85, &[]);
        assert!(
            c0.x_scale.is_finite()
                && c0.d0_scale.is_finite()
                && c0.d1_scale.is_finite()
                && c0.d2_scale.is_finite()
        );

        let s0 = 0.85f64;
        let s1 = 0.25f64;
        let x0 = 2.0f64;
        let ref_val = rk4_truth(x0, s0, s1);

        let solve_with_steps = |n: usize| -> (f64, f64) {
            let sigmas: Vec<f32> = (0..=n)
                .map(|i| (s0 + (s1 - s0) * (i as f64) / (n as f64)) as f32)
                .collect();
            let mut x_eu = x0 as f32;
            let mut x_er = x0 as f32;
            let mut prev_sigmas: Vec<f32> = Vec::new();
            let mut prev_denoised: Vec<f32> = Vec::new();

            for i in 0..n {
                let s = sigmas[i];
                let sn = sigmas[i + 1];
                let v_eu = rhs_x(f64::from(x_eu), f64::from(s)) as f32;
                x_eu += (sn - s) * v_eu;

                let lam = f64::from(s) / (1.0 - f64::from(s));
                let d0 = d_fn(lam) as f32;
                let coeffs = er_sde3_step_coeffs(s, sn, &prev_sigmas);
                x_er = er_sde3_step_f32(x_er, d0, &prev_denoised, coeffs);

                prev_sigmas.insert(0, s);
                prev_denoised.insert(0, d0);
                if prev_sigmas.len() > 2 {
                    prev_sigmas.pop();
                    prev_denoised.pop();
                }
            }
            (
                (f64::from(x_eu) - ref_val).abs(),
                (f64::from(x_er) - ref_val).abs(),
            )
        };

        let (eu8, er8) = solve_with_steps(8);
        let (eu16, er16) = solve_with_steps(16);
        let (eu32, er32) = solve_with_steps(32);

        assert!(
            er8 * 8.0 < eu8 && er16 * 20.0 < eu16,
            "expected ER-SDE-3 error << Euler: n=8 ({er8} vs {eu8}), n=16 ({er16} vs {eu16})"
        );
        assert!(
            er8 / er16 > 4.0 && er16 / er32 > 4.0,
            "expected super-linear convergence order > 1st-order Euler: er8={er8} er16={er16} er32={er32}"
        );
        assert!(
            er32 < 1.0e-4 && eu32 > 1.0e-3,
            "expected er32 ({er32}) << eu32 ({eu32})"
        );
    }

    #[test]
    fn krea2_dynamic_mu_linear_interpolation_and_clamping() {
        assert_eq!(krea2_dynamic_mu(256, KREA2_MAX_SEQ_LEN), 0.5);
        assert_eq!(krea2_dynamic_mu(4096, KREA2_MAX_SEQ_LEN), 0.90625);
        assert_eq!(
            krea2_dynamic_mu(4096, KREA2_MAX_SEQ_LEN).to_bits(),
            0.90625f32.to_bits()
        );
        assert_eq!(krea2_dynamic_mu(6400, KREA2_MAX_SEQ_LEN), 1.15);

        // Clamp at lower and upper bounds, and handle degenerate max_image_seq_len safely.
        assert_eq!(krea2_dynamic_mu(0, KREA2_MAX_SEQ_LEN), 0.5);
        assert_eq!(krea2_dynamic_mu(64, KREA2_MAX_SEQ_LEN), 0.5);
        assert_eq!(krea2_dynamic_mu(8192, KREA2_MAX_SEQ_LEN), 1.15);
        assert_eq!(krea2_dynamic_mu(16384, KREA2_MAX_SEQ_LEN), 1.15);
        assert_eq!(krea2_dynamic_mu(128, 256), 0.5);
        assert_eq!(krea2_dynamic_mu(512, 256), 1.15);
    }

    #[test]
    fn krea2_turbo_eight_step_sigmas_and_validation() {
        let sigmas = krea2_sigmas(8, KREA2_TURBO_MU).unwrap();
        assert_eq!(sigmas.len(), 9);
        assert_eq!(sigmas[0], 1.0);
        assert_eq!(sigmas[8], 0.0);
        assert!(sigmas.windows(2).all(|w| w[0] > w[1]));

        let shift = KREA2_TURBO_MU.exp();
        let expected = static_shift_sigmas(8, shift, FlowSchedule::Linspace).unwrap();
        assert_f32_bits_eq(&sigmas, &expected);

        let raw_1024_mu = krea2_dynamic_mu(4096, KREA2_MAX_SEQ_LEN);
        let raw_sigmas = krea2_sigmas(52, raw_1024_mu).unwrap();
        assert_eq!(raw_sigmas.len(), 53);
        assert_eq!(raw_sigmas[0], 1.0);
        assert_eq!(raw_sigmas[52], 0.0);

        assert!(krea2_sigmas(0, KREA2_TURBO_MU).is_err());
        assert!(krea2_sigmas(8, f32::NAN).is_err());
        assert!(krea2_sigmas(8, f32::INFINITY).is_err());
        assert!(krea2_sigmas(8, f32::NEG_INFINITY).is_err());
    }
}
