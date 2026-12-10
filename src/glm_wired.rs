use crate::chat::CliResult;
use serde::Serialize;
use std::path::Path;
use vesperforge::{load_policy, quant_convert};

const GIB: u64 = 1 << 30;

unsafe extern "C" {
    fn vf_glm_wired_exchange(requested: u64, previous: *mut u64) -> bool;
}

pub struct Budget {
    requested: u64,
    checkpoint: u64,
}

impl Budget {
    pub fn for_checkpoint(
        gib: u64, path: &Path, load: load_policy::ModelLoad, target: quant_convert::Target, streams: usize,
    ) -> CliResult<Self> {
        let requested = gib
            .checked_mul(GIB)
            .ok_or("The wired budget is too large")?;
        let limits = vesperforge::bench_memory::wired_limits();
        let host = vesperforge::text::host_memory_bytes().unwrap_or(0);
        let checkpoint = load_policy::planned_resident_weight_bytes(path, load, target, streams, limits, host, requested)?;
        if requested < checkpoint {
            return Err(format!(
                "The wired budget must cover {:.2} GiB of resident checkpoint weights",
                checkpoint as f64 / GIB as f64,
            )
            .into());
        }
        Ok(Self {
            requested,
            checkpoint,
        })
    }

    pub fn default_for_checkpoint(
        path: &Path, candidates_gib: &[u64], load: load_policy::ModelLoad, target: quant_convert::Target, streams: usize,
    ) -> CliResult<Option<Self>> {
        Ok(load_policy::default_wired_for_load(path, candidates_gib, load, target, streams)?
            .map(|(requested, checkpoint)| Self { requested, checkpoint }))
    }

    pub fn enter(self) -> CliResult<Scope> {
        self.enter_observed(|_| {})
    }

    pub fn enter_observed(self, observe: impl FnOnce(Admission)) -> CliResult<Scope> {
        let mut limits = vesperforge::bench_memory::wired_limits()
            .ok_or("Could not read Metal or host memory limits for the wired budget")?;
        let [recommended, _, _, wired_override] = limits;
        let needed = self.requested.saturating_add(load_policy::scaled_host_reserve(recommended));
        if self.requested >= recommended || (wired_override > 0 && self.requested >= wired_override) {
            admit(self.requested, limits)?;
        }
        if vesperforge::text::host_memory_bytes().is_some_and(|total| needed > total) {
            return Err(format!(
                "The wired budget needs {} GiB including the host reserve, exceeding total host memory",
                needed / GIB,
            )
            .into());
        }
        // XNU IOGPU unpins large wired pools asynchronously for ~1-3s after a prior GPU process exits.
        for step in 0..20 {
            if limits[1] >= needed && limits[2] == 1 {
                break;
            }
            vesperforge::signal::check()?;
            if step == 4 {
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
        let [recommended, reclaimable, pressure, wired_override] = limits;
        observe(Admission {
            requested_bytes: self.requested,
            checkpoint_bytes: self.checkpoint,
            recommended_bytes: recommended,
            reclaimable_bytes: reclaimable,
            pressure,
            system_wired_override_bytes: wired_override,
        });
        admit(self.requested, limits)?;
        let mut previous = 0;
        if !unsafe { vf_glm_wired_exchange(self.requested, &mut previous) } {
            return Err("Could not apply the wired budget".into());
        }
        Ok(Scope {
            previous: Some(previous),
            receipt: Receipt {
                requested_bytes: self.requested,
                checkpoint_bytes: self.checkpoint,
                previous_bytes: previous,
                restored_bytes: previous,
                metal_recommended_bytes: recommended,
                host_reclaimable_estimate_bytes: reclaimable,
            },
        })
    }
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / GIB as f64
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
    if requested.saturating_add(load_policy::scaled_host_reserve(recommended)) > reclaimable {
        return Err(format!(
            "The wired budget needs {} GiB of estimated reclaimable memory including the host reserve. The system reports {:.2} GiB",
            requested.saturating_add(load_policy::scaled_host_reserve(recommended)) / GIB,
            gib(reclaimable),
        ));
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
            gib, &dir, load_policy::ModelLoad::Plain, quant_convert::Target::Auto, 1,
        );
        let too_small = budget(1);
        let fits = budget(2);
        fs::remove_dir_all(&dir).unwrap();

        let err = too_small.err().expect("one GiB is below the converted weight floor").to_string();
        assert!(err.contains("wired budget must cover"), "{err}");
        assert_eq!(fits.unwrap().checkpoint, bytes);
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
}

#[derive(Serialize)]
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
