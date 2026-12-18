//! Host description and memory counters for the probe.
//!
//! The parent process reads these through sysctl and Mach calls only. It never opens a
//! Metal device, so a second Metal process does not change the workers' shader cache.

use std::ffi::{CStr, CString};
use std::mem::{MaybeUninit, size_of};
use std::ptr;

use serde_json::{Map, Value, json};

fn sysctl_raw(name: &str, out: *mut libc::c_void, size: &mut usize) -> bool {
    let Ok(name) = CString::new(name) else {
        return false;
    };
    // SAFETY: The callers pass writable storage of `size` bytes.
    unsafe { libc::sysctlbyname(name.as_ptr(), out, size, ptr::null_mut(), 0) == 0 }
}

pub fn sysctl_text(name: &str) -> Option<String> {
    let mut size = 0usize;
    if !sysctl_raw(name, ptr::null_mut(), &mut size) || size == 0 {
        return None;
    }
    let mut buffer = vec![0u8; size];
    if !sysctl_raw(name, buffer.as_mut_ptr().cast(), &mut size) {
        return None;
    }
    let text = CStr::from_bytes_until_nul(&buffer)
        .ok()?
        .to_str()
        .ok()?
        .trim()
        .to_owned();
    (!text.is_empty()).then_some(text)
}

pub fn sysctl_int(name: &str) -> Option<i64> {
    let mut value = [0u8; 8];
    let mut size = value.len();
    if !sysctl_raw(name, value.as_mut_ptr().cast(), &mut size) {
        return None;
    }
    match size {
        4 => Some(i64::from(i32::from_ne_bytes(value[..4].try_into().ok()?))),
        8 => Some(i64::from_ne_bytes(value)),
        _ => None,
    }
}

/// System memory counters that the guard compares before and after each worker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    /// False when a read failed. The other fields are then not meaningful.
    pub complete: bool,
    pub swap_used_bytes: u64,
    pub swapout_pages: u64,
    pub compressed_pages: u64,
    pub available_bytes: u64,
    pub pressure_level: i64,
}

#[allow(deprecated)] // mach_host_self is stable libSystem ABI.
pub fn counters() -> Counters {
    let mut out = Counters::default();
    let mut read = 0;
    let mut swap = MaybeUninit::<libc::xsw_usage>::zeroed();
    let mut size = size_of::<libc::xsw_usage>();
    if sysctl_raw("vm.swapusage", swap.as_mut_ptr().cast(), &mut size)
        && size == size_of::<libc::xsw_usage>()
    {
        // SAFETY: sysctl filled the whole structure.
        out.swap_used_bytes = unsafe { swap.assume_init() }.xsu_used;
        read += 1;
    }
    let mut stats = MaybeUninit::<libc::vm_statistics64>::zeroed();
    let mut count = libc::HOST_VM_INFO64_COUNT;
    // SAFETY: HOST_VM_INFO64 fills vm_statistics64 storage counted in integers.
    let ok = unsafe {
        libc::host_statistics64(
            libc::mach_host_self(),
            libc::HOST_VM_INFO64,
            stats.as_mut_ptr().cast(),
            &mut count,
        ) == libc::KERN_SUCCESS
    };
    if ok {
        // SAFETY: host_statistics64 succeeded.
        let stats = unsafe { stats.assume_init() };
        let page = sysctl_int("hw.pagesize").unwrap_or(16384) as u64;
        out.swapout_pages = stats.swapouts;
        out.compressed_pages = u64::from(stats.compressor_page_count);
        let free_and_inactive = u64::from(stats.free_count) + u64::from(stats.inactive_count);
        let free_and_files = u64::from(stats.free_count.saturating_sub(stats.speculative_count))
            + u64::from(stats.external_page_count);
        out.available_bytes = free_and_inactive.max(free_and_files) * page;
        read += 1;
    }
    if let Some(level) = sysctl_int("kern.memorystatus_vm_pressure_level") {
        out.pressure_level = level;
        read += 1;
    }
    out.complete = read == 3;
    out
}

/// GPU and MLX facts that a worker reports as `key value` lines.
#[derive(Clone, Debug, Default)]
pub struct Gpu {
    pub lines: Vec<(String, String)>,
}

impl Gpu {
    pub fn get(&self, key: &str) -> Option<&str> {
        self.lines
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }
    fn number(&self, key: &str) -> Option<u64> {
        self.get(key)?.parse().ok()
    }
    pub fn nax(&self) -> bool {
        self.get("nax") == Some("1")
    }
    pub fn apple11_nax(&self) -> bool {
        self.get("apple11_nax") == Some("1")
    }
    pub fn metal(&self) -> bool {
        self.get("metal") == Some("1")
    }
}

/// True for a GPU that a hypervisor presents, such as `Apple Paravirtual device`.
pub fn virtual_gpu_name(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    ["paravirtual", "virtual", "virtio"]
        .iter()
        .any(|word| name.contains(word))
}

/// The `host` section: hardware and OS facts without serial numbers, names or paths.
pub fn describe(gpu: &Gpu) -> Map<String, Value> {
    let chip = sysctl_text("machdep.cpu.brand_string");
    let gpu_name = gpu.get("gpu_name").map(str::to_owned);
    let vm = sysctl_int("kern.hv_vmm_present").is_some_and(|v| v == 1);
    let virtual_gpu = gpu_name.as_deref().is_some_and(virtual_gpu_name);
    let os = match (
        sysctl_text("kern.osproductversion"),
        sysctl_text("kern.osversion"),
    ) {
        (Some(version), Some(build)) => Some(format!("macOS {version} ({build})")),
        (Some(version), None) => Some(format!("macOS {version}")),
        _ => None,
    };
    let mut host = Map::new();
    let mut put = |key: &str, value: Value| {
        if !value.is_null() {
            host.insert(key.to_owned(), value);
        }
    };
    put("chip", json!(chip));
    put("model_id", json!(sysctl_text("hw.model")));
    put("cpu_cores", json!(sysctl_int("hw.ncpu")));
    put(
        "performance_cores",
        json!(sysctl_int("hw.perflevel0.physicalcpu")),
    );
    put(
        "efficiency_cores",
        json!(sysctl_int("hw.perflevel1.physicalcpu")),
    );
    put("gpu_name", json!(gpu_name));
    put(
        "gpu_cores",
        json!(gpu.number("gpu_cores").filter(|&n| n > 0)),
    );
    put("gpu_architecture", json!(gpu.get("info.architecture")));
    put("nax", json!(gpu.nax()));
    put("apple11_nax", json!(gpu.apple11_nax()));
    put("virtual_gpu", json!(virtual_gpu));
    put("virtual_machine", json!(vm));
    put("ram_bytes", json!(sysctl_int("hw.memsize")));
    put(
        "metal_limit_bytes",
        json!(gpu.number("recommended_working_set_bytes")),
    );
    put(
        "metal_max_buffer_bytes",
        json!(gpu.number("max_buffer_bytes")),
    );
    put("os", json!(os));
    host
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn virtual_gpu_names_are_flagged() {
        assert!(virtual_gpu_name("Apple Paravirtual device"));
        assert!(!virtual_gpu_name("Apple M4 Max"));
    }

    #[test]
    fn host_section_holds_no_identifying_fields() {
        let gpu = Gpu {
            lines: vec![
                ("gpu_name".into(), "Apple M9".into()),
                ("nax".into(), "1".into()),
                ("apple11_nax".into(), "1".into()),
                ("recommended_working_set_bytes".into(), "1024".into()),
            ],
        };
        let host = describe(&gpu);
        assert_eq!(host["gpu_name"], "Apple M9");
        assert_eq!(host["nax"], true);
        assert_eq!(host["apple11_nax"], true);
        assert_eq!(host["virtual_gpu"], false);
        assert_eq!(host["metal_limit_bytes"], 1024);
        for key in host.keys() {
            assert!(
                !key.contains("serial") && !key.contains("host_name") && !key.contains("user"),
                "{key}"
            );
        }
    }

    #[test]
    fn counters_read_the_live_host() {
        let sample = counters();
        assert!(sample.complete);
        assert!(sample.available_bytes > 0);
    }
}
