use crate::chat::CliResult;
use serde::Serialize;
use std::path::Path;
use vesperforge::text::{glm_checkpoint_bytes, indexed_checkpoint_bytes};

const GIB: u64 = 1 << 30;
const HOST_RESERVE_BYTES: u64 = 16 * GIB;

unsafe extern "C" {
    fn vf_glm_wired_exchange(requested: u64, previous: *mut u64) -> bool;
}

pub struct Budget {
    requested: u64,
    checkpoint: u64,
}

impl Budget {
    pub fn for_checkpoint(gib: u64, path: &Path) -> CliResult<Self> {
        let requested = gib
            .checked_mul(GIB)
            .ok_or("The GLM wired budget is too large")?;
        let checkpoint = glm_checkpoint_bytes(path)?;
        if requested < checkpoint {
            return Err(format!(
                "The GLM wired budget must cover {:.2} GiB of indexed checkpoint files",
                checkpoint as f64 / GIB as f64,
            )
            .into());
        }
        Ok(Self {
            requested,
            checkpoint,
        })
    }

    #[allow(dead_code)]
    pub fn default_for_checkpoint(path: &Path, gib: u64) -> CliResult<Option<Self>> {
        Self::default_for_indexed_checkpoint(path, &[gib])
    }

    #[allow(dead_code)]
    pub fn default_for_indexed_checkpoint(
        path: &Path,
        candidates_gib: &[u64],
    ) -> CliResult<Option<Self>> {
        let Some(mut limits) = vesperforge::bench_memory::wired_limits() else {
            return Ok(None);
        };
        let mut eligible = Vec::new();
        for &gib in candidates_gib {
            let Some(req) = gib.checked_mul(GIB) else {
                continue;
            };
            if req < limits[0] && (limits[3] == 0 || req < limits[3]) {
                eligible.push(req);
            }
        }
        if eligible.is_empty() {
            return Ok(None);
        }
        let top_needed = eligible[0].saturating_add(HOST_RESERVE_BYTES);
        // Wait up to 30s for XNU IOGPU to unpin large wired/GPU pools after a 200+ GiB process exits.
        for _ in 0..120 {
            if limits[1] >= top_needed && limits[2] == 1 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(250));
            if let Some(updated) = vesperforge::bench_memory::wired_limits() {
                limits = updated;
            }
        }
        let checkpoint = indexed_checkpoint_bytes(path)?;
        for requested in eligible {
            if checkpoint <= requested && admit(requested, limits).is_ok() {
                return Ok(Some(Self {
                    requested,
                    checkpoint,
                }));
            }
        }
        Ok(None)
    }

    pub fn requested_bytes(&self) -> u64 {
        self.requested
    }

    pub fn enter(self) -> CliResult<Scope> {
        self.enter_observed(|_| {})
    }

    pub fn enter_observed(self, observe: impl FnOnce(Admission)) -> CliResult<Scope> {
        let needed = self.requested.saturating_add(HOST_RESERVE_BYTES);
        let mut limits = vesperforge::bench_memory::wired_limits()
            .ok_or("Could not read Metal or host memory limits for GLM")?;
        // XNU IOGPU unpins large wired pools asynchronously for ~1-3s after a prior GPU process exits.
        for _ in 0..20 {
            if limits[1] >= needed && limits[2] == 1 {
                break;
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
            return Err("Could not apply the GLM wired budget".into());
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
/// raises only through `iogpu.wired_limit_mb`; a 256 GiB host therefore admits 192 GiB once
/// that sysctl sits above 192 GiB and 208 GiB (budget plus the 16 GiB reserve) are reclaimable.
fn admit(requested: u64, limits: [u64; 4]) -> Result<(), String> {
    let [recommended, reclaimable, pressure, wired_override] = limits;
    if requested >= recommended || (wired_override > 0 && requested >= wired_override) {
        return Err(format!(
            "Choose a GLM wired budget below the Metal and system wired limits: requested {:.2} GiB, Metal recommended {:.2} GiB, iogpu.wired_limit_mb {:.2} GiB (raise it above the budget to admit it)",
            gib(requested),
            gib(recommended),
            gib(wired_override),
        ));
    }
    if pressure != 1 {
        return Err("The GLM wired option requires normal system memory pressure".into());
    }
    if requested.saturating_add(HOST_RESERVE_BYTES) > reclaimable {
        return Err(format!(
            "The GLM wired budget needs {} GiB of estimated reclaimable memory including the 16 GiB reserve. The system reports {:.2} GiB",
            requested / GIB + 16,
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
        assert!(admit(BUDGET, [raised, BUDGET + HOST_RESERVE_BYTES, 1, raised]).is_ok());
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
                return Err("The active Metal wired limit changed during GLM inference".into());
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
