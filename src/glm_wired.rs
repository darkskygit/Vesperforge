use crate::chat::CliResult;
use serde::Serialize;
use std::path::Path;
use vesperforge::{dflash2, load_policy, quant_convert};

const GIB: u64 = 1 << 30;

unsafe extern "C" {
    fn vf_glm_wired_exchange(requested: u64, previous: *mut u64) -> bool;
}

pub enum Budget<'a> {
    Explicit { requested: u64, checkpoint: u64 },
    Automatic(load_policy::AutomaticWiredPlan<'a>),
}

impl<'a> Budget<'a> {
    pub fn for_checkpoint(
        budget_gib: u64, path: &Path, load: load_policy::ModelLoad, target: quant_convert::Target, streams: usize,
        gguf: Option<&vesperforge::gguf::Checkpoint>,
    ) -> CliResult<Self> {
        let requested = budget_gib
            .checked_mul(GIB)
            .ok_or_else(|| {
                vesperforge::text::TextError::wired_admission("The wired budget is too large".into())
            })?;
        let limits = vesperforge::bench_memory::wired_limits();
        let host = vesperforge::text::host_memory_bytes().unwrap_or(0);
        let checkpoint = load_policy::planned_resident_weight_bytes_with_gguf(
            path, load, target, streams, limits, host, requested, gguf,
        )?;
        if requested < checkpoint {
            return Err(vesperforge::text::TextError::wired_admission(format!(
                "The wired budget must cover {:.2} GiB of resident checkpoint weights",
                gib(checkpoint),
            ))
            .into());
        }
        Ok(Self::Explicit { requested, checkpoint })
    }

    pub fn default_for_checkpoint(
        path: &Path, candidates_gib: Option<&'a [u64]>, load: load_policy::ModelLoad,
        target: quant_convert::Target, streams: usize,
        gguf: Option<&vesperforge::gguf::Checkpoint>,
        draft: Option<(&dflash2::DFlash2Config, dflash2::DraftQuant)>,
    ) -> CliResult<Option<Self>> {
        let extra_resident = if let Some((config, quant)) =
            draft.filter(|_| candidates_gib.is_some_and(|rungs| rungs.is_empty()))
        {
            load_policy::dflash2_wired_reserve(config, quant, streams)?
        } else {
            0
        };
        Ok(load_policy::default_wired_for_load_with_gguf(
            path, candidates_gib, load, target, streams, gguf, extra_resident,
        )?.map(Self::Automatic))
    }

    pub fn enter(self) -> CliResult<Scope> {
        self.enter_observed(|_| {})
    }

    pub fn enter_observed(self, observe: impl FnOnce(Admission)) -> CliResult<Scope> {
        let mut limits = vesperforge::bench_memory::wired_limits()
            .ok_or("Could not read Metal or host memory limits for the wired budget")?;
        let (requested, _) = self.selected();
        if let Self::Explicit { .. } = self {
            let [recommended, _, _, wired_override] = limits;
            if requested >= recommended || (wired_override > 0 && requested >= wired_override) {
                admit(requested, limits)?;
            }
            let needed = requested.saturating_add(load_policy::scaled_host_reserve(recommended));
            if let Some(total) = vesperforge::text::host_memory_bytes().filter(|&total| needed > total) {
                return Err(shortfall("total host memory", needed, total).into());
            }
        }
        // XNU IOGPU unpins large wired pools asynchronously for ~1-3s after a prior GPU process exits.
        for step in 0..20 {
            if load_policy::wired_admits(requested, limits) {
                break;
            }
            vesperforge::signal::check()?;
            if step == 4 {
                let needed = requested.saturating_add(load_policy::scaled_host_reserve(limits[0]));
                eprintln!(
                    "vesperforge: waiting for GPU memory to settle (need {:.2} GiB reclaimable, currently {:.2} GiB)",
                    gib(needed),
                    gib(limits[1]),
                );
            }
            std::thread::sleep(std::time::Duration::from_millis(250));
            if let Some(updated) = vesperforge::bench_memory::wired_limits() {
                limits = updated;
            }
        }
        let admission = self.admission(limits, observe)?;
        let requested = admission.requested_bytes;
        let model_limit_bytes = match &self {
            Self::Automatic(plan) => plan.reserved_model_limit(requested),
            Self::Explicit { .. } => None,
        };
        let mut previous = 0;
        if !unsafe { vf_glm_wired_exchange(requested, &mut previous) } {
            return Err("Could not apply the wired budget".into());
        }
        Ok(Scope {
            previous: Some(previous),
            receipt: Receipt {
                requested_bytes: requested,
                checkpoint_bytes: admission.checkpoint_bytes,
                previous_bytes: previous,
                restored_bytes: previous,
                metal_recommended_bytes: admission.recommended_bytes,
                host_reclaimable_estimate_bytes: admission.reclaimable_bytes,
                model_limit_bytes,
            },
        })
    }

    fn selected(&self) -> (u64, u64) {
        match self {
            Self::Explicit { requested, checkpoint } => (*requested, *checkpoint),
            Self::Automatic(plan) => plan.selected(),
        }
    }

    fn admission(&self, limits: [u64; 4], observe: impl FnOnce(Admission)) -> CliResult<Admission> {
        let initial = self.selected();
        let selected = match self {
            Self::Explicit { .. } => Ok(initial),
            Self::Automatic(plan) => plan.reselect(limits),
        };
        let (requested, checkpoint) = selected.as_ref().copied().unwrap_or(initial);
        let [recommended, reclaimable, pressure, wired_override] = limits;
        let admission = Admission {
            requested_bytes: requested,
            checkpoint_bytes: checkpoint,
            recommended_bytes: recommended,
            reclaimable_bytes: reclaimable,
            pressure,
            system_wired_override_bytes: wired_override,
        };
        observe(admission);
        selected?;
        admit(requested, limits)?;
        Ok(admission)
    }
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / GIB as f64
}

fn shortfall(memory: &str, needed: u64, available: u64) -> String {
    format!(
        "The wired budget needs {:.2} GiB including the host reserve. The system reports {:.2} GiB of {memory} (short by {:.2} GiB)",
        gib(needed),
        gib(available),
        gib(needed.saturating_sub(available)),
    )
}

/// Admission rule for a wired budget, given `[recommended, reclaimable, pressure, override]`.
/// MLX refuses a wired limit at or above Metal's `recommendedMaxWorkingSetSize`, which macOS
/// raises through `iogpu.wired_limit_mb`. A 256 GiB host admits 192 GiB once
/// that sysctl sits above 192 GiB and 208 GiB (budget plus the 16 GiB reserve) are reclaimable.
fn admit(requested: u64, limits: [u64; 4]) -> Result<(), String> {
    let [recommended, reclaimable, pressure, wired_override] = limits;
    if requested >= recommended || (wired_override > 0 && requested >= wired_override) {
        return Err(format!(
            "Choose a wired budget below the Metal and system wired limits: requested {:.2} GiB, Metal recommended {:.2} GiB, iogpu.wired_limit_mb {:.2} GiB (raise it above the budget to admit it)",
            gib(requested),
            gib(recommended),
            gib(wired_override),
        ));
    }
    if pressure != 1 {
        return Err("The wired option requires normal system memory pressure".into());
    }
    let needed = requested.saturating_add(load_policy::scaled_host_reserve(recommended));
    if needed > reclaimable {
        return Err(shortfall("estimated reclaimable memory", needed, reclaimable));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const BUDGET: u64 = 192 * GIB;

    #[test]
    fn manual_wired_budget_covers_normalized_hf_weights() {
        use std::{fs, io::Write};

        let dir = std::env::temp_dir().join(format!("vf-wired-hf-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("config.json"), r#"{"model_type":"qwen3_5"}"#).unwrap();
        let bytes = GIB + 2;
        let header = serde_json::json!({
            "model.layers.0.self_attn.q_proj.weight": {
                "dtype": "BF16",
                "shape": [1, bytes / 2],
                "data_offsets": [0, bytes],
            }
        }).to_string();
        let mut shard = fs::File::create(dir.join("model.safetensors")).unwrap();
        shard.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        shard.write_all(header.as_bytes()).unwrap();
        // Only the header has payload. The planner must not read the sparse tensor.
        shard.set_len(8 + header.len() as u64 + bytes).unwrap();
        let budget = |gib| Budget::for_checkpoint(
            gib, &dir, load_policy::ModelLoad::Plain, quant_convert::Target::Auto, 1, None,
        );
        let too_small = budget(1);
        let fits = budget(2);
        fs::remove_dir_all(&dir).unwrap();

        let err = too_small.err().expect("one GiB is below the converted weight floor").to_string();
        assert!(err.contains("wired budget must cover"), "{err}");
        assert_eq!(fits.unwrap().selected(), (2 * GIB, bytes));
    }

    #[test]
    fn automatic_wired_admission_shrinks_on_a_fresh_sample() {
        let initial = [120 * GIB, 108 * GIB + 95 * GIB / 100, 1, 98 * GIB + 80 * GIB / 100];
        let final_sample = [initial[0], 108 * GIB + 62 * GIB / 100, 1, initial[3]];
        let floor = 98 * GIB + GIB / 2;
        let plan = load_policy::plan_text_wired(&[104], initial, 128 * GIB, floor, 0, 1).unwrap();
        let (requested, _) = plan.selected();
        assert_eq!(requested, initial[3] - 1);
        assert!(admit(requested, initial).is_ok());
        assert!(admit(requested, final_sample).is_err());

        let budget = Budget::Automatic(plan);
        let admission = budget.admission(final_sample, |observed| {
            assert_eq!(observed.requested_bytes, floor);
            assert_eq!(observed.checkpoint_bytes, floor);
            assert_eq!(observed.reclaimable_bytes, final_sample[1]);
        }).unwrap();
        assert_eq!(admission.requested_bytes, floor);
        assert!(admission.requested_bytes < requested);

        let too_small = [initial[0], 108 * GIB + 40 * GIB / 100, 1, initial[3]];
        let err = budget.admission(too_small, |_| {}).err().unwrap().to_string();
        assert!(err.contains("needs 98.50 GiB of resident weights"), "{err}");
        assert!(err.contains("Only 98.40 GiB is admissible"), "{err}");
        assert!(err.contains("short by 0.10 GiB"), "{err}");
    }

    #[test]
    fn manual_wired_admission_rejects_the_same_request_after_reclaimable_memory_drops() {
        let recommended = 119 * GIB + 4 * GIB / 10;
        let initial = [recommended, 108 * GIB + 95 * GIB / 100, 1, 0];
        let final_sample = [recommended, 108 * GIB + 62 * GIB / 100, 1, 0];
        let requested = 99 * GIB;
        let budget = Budget::Explicit { requested, checkpoint: 98 * GIB };
        assert!(budget.admission(initial, |_| {}).is_ok());

        let err = budget.admission(final_sample, |observed| {
            assert_eq!(observed.requested_bytes, requested);
            assert_eq!(observed.reclaimable_bytes, final_sample[1]);
        }).err().unwrap().to_string();
        assert_eq!(
            err,
            "The wired budget needs 108.95 GiB including the host reserve. The system reports 108.62 GiB of estimated reclaimable memory (short by 0.33 GiB)",
        );
    }

    #[test]
    fn studio_256_gib_admits_192_gib_with_raised_wired_limit() {
        // iogpu.wired_limit_mb=240000 raises Metal's recommended working set to the same value.
        let raised = 240_000 << 20;
        assert!(admit(BUDGET, [raised, 230 * GIB, 1, raised]).is_ok());
        assert!(admit(196 * GIB, [raised, 230 * GIB, 1, raised]).is_ok());
    }

    #[test]
    fn studio_256_gib_rejects_budgets_at_the_limits() {
        // Stock macOS leaves roughly 75% of a 256 GiB host to Metal.
        assert!(admit(BUDGET, [BUDGET, 230 * GIB, 1, 0]).is_err());
        let raised = 240_000 << 20;
        assert!(admit(BUDGET, [raised, 200 * GIB, 1, raised]).is_err());
        assert!(admit(BUDGET, [raised, 230 * GIB, 2, raised]).is_err());
        assert!(admit(BUDGET, [raised, BUDGET + 16 * GIB, 1, raised]).is_ok());
    }
}

#[derive(Clone, Copy, Serialize)]
pub struct Receipt {
    requested_bytes: u64,
    checkpoint_bytes: u64,
    previous_bytes: u64,
    restored_bytes: u64,
    metal_recommended_bytes: u64,
    host_reclaimable_estimate_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    model_limit_bytes: Option<u64>,
}

#[derive(Clone, Copy, Serialize)]
pub struct Admission {
    requested_bytes: u64,
    checkpoint_bytes: u64,
    recommended_bytes: u64,
    reclaimable_bytes: u64,
    pressure: u64,
    system_wired_override_bytes: u64,
}

pub struct Scope {
    previous: Option<u64>,
    receipt: Receipt,
}

impl Scope {
    pub(crate) fn receipt(&self) -> Receipt {
        self.receipt
    }

    pub fn effective_model_limit_bytes(&self) -> u64 {
        self.receipt.model_limit_bytes.unwrap_or(self.receipt.requested_bytes)
    }

    fn restore(&mut self) -> CliResult<()> {
        if let Some(previous) = self.previous {
            let mut applied = 0;
            if !unsafe { vf_glm_wired_exchange(previous, &mut applied) } {
                return Err("Could not restore the previous Metal wired limit".into());
            }
            self.previous = None;
            if applied != self.receipt.requested_bytes {
                return Err("The active Metal wired limit changed during inference".into());
            }
        }
        Ok(())
    }

    pub fn finish(mut self) -> CliResult<Receipt> {
        self.restore()?;
        Ok(self.receipt)
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        let _ = self.restore();
    }
}
