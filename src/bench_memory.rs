//! Darwin process, VM and accelerator counters used by the benchmark.

use std::{
    ffi::{c_char, c_void},
    mem::{MaybeUninit, offset_of, size_of},
    ptr,
    sync::{
        OnceLock,
        atomic::{AtomicPtr, Ordering},
    },
};

use serde::Serialize;

const TASK_VM_INFO: libc::task_flavor_t = 22;
const TASK_VM_INFO_COUNT: libc::mach_msg_type_number_t =
    (size_of::<TaskVmInfo>() / size_of::<libc::natural_t>()) as libc::mach_msg_type_number_t;
const TASK_VM_INFO_REV3_COUNT: libc::mach_msg_type_number_t = 84;

#[repr(C, packed(4))]
#[derive(Clone, Copy)]
struct TaskVmInfo {
    virtual_size: u64,
    region_count: i32,
    page_size: i32,
    resident_size: u64,
    resident_size_peak: u64,
    _pad_to_phys_footprint: [u8; 112],
    phys_footprint: u64,
    _bounds: [u64; 2],
    ledger_phys_footprint_peak: i64,
    _tail: [u8; 196],
}

const _: () = {
    assert!(size_of::<TaskVmInfo>() == 372);
    assert!(TASK_VM_INFO_COUNT == 93);
    assert!(offset_of!(TaskVmInfo, resident_size) == 16);
    assert!(offset_of!(TaskVmInfo, resident_size_peak) == 24);
    assert!(offset_of!(TaskVmInfo, phys_footprint) == 144);
    assert!(offset_of!(TaskVmInfo, ledger_phys_footprint_peak) == 168);
};

#[derive(Clone, Copy, Default, Serialize)]
pub struct Memory {
    pub rss_bytes: u64,
    pub rss_peak_bytes: u64,
    pub footprint_bytes: u64,
    pub footprint_peak_bytes: u64,
    pub metal_allocated_bytes: u64,
    pub mlx_active_bytes: u64,
    pub mlx_peak_bytes: u64,
    pub mlx_cache_bytes: u64,
    pub system_vm_page_size_bytes: u64,
    pub system_page_ins: u64,
    pub system_page_outs: u64,
    pub system_swap_ins: u64,
    pub system_swap_outs: u64,
    pub system_swap_used_bytes: u64,
    pub system_compressor_pages: u64,
    pub system_pressure_level: u64,
}

impl Memory {
    pub fn sample() -> Self {
        let mut out = Self::default();
        if let Some((vm, count)) = task_vm() {
            let rss = vm.resident_size;
            let rss_peak = vm.resident_size_peak;
            let footprint = vm.phys_footprint;
            let footprint_peak = vm.ledger_phys_footprint_peak;
            out.rss_bytes = rss;
            out.rss_peak_bytes = rss_peak;
            out.footprint_bytes = footprint;
            if count >= TASK_VM_INFO_REV3_COUNT && footprint_peak > 0 {
                out.footprint_peak_bytes = footprint_peak as u64;
            }
        }
        if out.rss_peak_bytes == 0 {
            out.rss_peak_bytes = peak_rss().unwrap_or_default();
        }
        out.rss_peak_bytes = out.rss_peak_bytes.max(out.rss_bytes);
        if let Some(system) = system_vm(host()) {
            out.system_vm_page_size_bytes = page_size();
            out.system_page_ins = system.pageins;
            out.system_page_outs = system.pageouts;
            out.system_swap_ins = system.swapins;
            out.system_swap_outs = system.swapouts;
            out.system_compressor_pages = u64::from(system.compressor_page_count);
        }
        if let Some(swap) = swap_usage() {
            out.system_swap_used_bytes = swap.xsu_used;
        }
        out.system_pressure_level =
            int_sysctl(c"kern.memorystatus_vm_pressure_level").unwrap_or_default() as u64;
        out.metal_allocated_bytes = metal_size(c"currentAllocatedSize").unwrap_or_default();
        // SAFETY: The shim synchronously writes only the three supplied counters.
        unsafe {
            vf_mlx_memory(
                &mut out.mlx_active_bytes,
                &mut out.mlx_peak_bytes,
                &mut out.mlx_cache_bytes,
            )
        };
        out
    }
}

#[allow(deprecated)] // mach_task_self is stable libSystem ABI.
fn task_vm() -> Option<(TaskVmInfo, libc::mach_msg_type_number_t)> {
    let mut vm = MaybeUninit::<TaskVmInfo>::zeroed();
    let mut count = TASK_VM_INFO_COUNT;
    // SAFETY: TASK_VM_INFO populates the packed 372-byte Mach task_vm_info_data_t buffer.
    unsafe {
        (libc::task_info(
            libc::mach_task_self(),
            TASK_VM_INFO,
            vm.as_mut_ptr().cast(),
            &mut count,
        ) == libc::KERN_SUCCESS)
            .then(|| (vm.assume_init(), count))
    }
}

fn peak_rss() -> Option<u64> {
    let mut usage = MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: getrusage initializes the supplied process counter structure.
    unsafe {
        (libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) == 0)
            .then(|| usage.assume_init().ru_maxrss as u64)
    }
}

#[allow(deprecated)] // mach_host_self is stable libSystem ABI.
fn host() -> libc::mach_port_t {
    static HOST: OnceLock<libc::mach_port_t> = OnceLock::new();
    // SAFETY: Own a single send right for the lifetime of the process.
    *HOST.get_or_init(|| unsafe { libc::mach_host_self() })
}

fn system_vm(host: libc::mach_port_t) -> Option<libc::vm_statistics64> {
    let mut stats = MaybeUninit::<libc::vm_statistics64>::zeroed();
    let mut count = libc::HOST_VM_INFO64_COUNT;
    // SAFETY: HOST_VM_INFO64 accepts vm_statistics64 storage, counted in integers.
    unsafe {
        (libc::host_statistics64(
            host,
            libc::HOST_VM_INFO64,
            stats.as_mut_ptr().cast(),
            &mut count,
        ) == libc::KERN_SUCCESS)
            .then(|| stats.assume_init())
    }
}

fn page_size() -> u64 {
    // SAFETY: libSystem exposes the system page size as a read-only-after-init value.
    unsafe { vm_kernel_page_size as u64 }
}

fn int_sysctl(name: &std::ffi::CStr) -> Option<i32> {
    let mut value = 0_i32;
    sysctl(name, (&mut value as *mut i32).cast(), size_of::<i32>()).then_some(value)
}

fn swap_usage() -> Option<libc::xsw_usage> {
    let mut usage = MaybeUninit::<libc::xsw_usage>::zeroed();
    if sysctl(
        c"vm.swapusage",
        usage.as_mut_ptr().cast(),
        size_of::<libc::xsw_usage>(),
    ) {
        // SAFETY: swapusage returned the complete xsw_usage value.
        Some(unsafe { usage.assume_init() })
    } else {
        None
    }
}

fn sysctl(name: &std::ffi::CStr, out: *mut c_void, bytes: usize) -> bool {
    let mut size = bytes;
    // SAFETY: The private callers supply appropriately sized writable storage.
    let result = unsafe { libc::sysctlbyname(name.as_ptr(), out, &mut size, ptr::null_mut(), 0) };
    result == 0 && size == bytes
}

fn metal_size(selector: &std::ffi::CStr) -> Option<u64> {
    static DEVICE: OnceLock<AtomicPtr<c_void>> = OnceLock::new();
    // SAFETY: Retain the process-wide Metal device returned by Create. Both
    // callers send only MTLDevice selectors taking no arguments and returning NSUInteger.
    let device = DEVICE
        .get_or_init(|| AtomicPtr::new(unsafe { MTLCreateSystemDefaultDevice() }))
        .load(Ordering::Relaxed);
    (!device.is_null())
        .then(|| unsafe { objc_msgSend(device, sel_registerName(selector.as_ptr())) })
}

fn available_bytes(system: &libc::vm_statistics64) -> u64 {
    let free_and_inactive = u64::from(system.free_count) + u64::from(system.inactive_count);
    let free_and_file_cache = u64::from(system.free_count.saturating_sub(system.speculative_count))
        + u64::from(system.external_page_count);
    free_and_inactive.max(free_and_file_cache) * page_size()
}

/// Process physical footprint and active MLX bytes. Allocator cache bytes are reclaimable.
pub fn live_process_memory() -> Option<[u64; 2]> {
    let (vm, _) = task_vm()?;
    let (mut active, mut peak, mut cache) = (0, 0, 0);
    // SAFETY: The shim synchronously writes the three MLX allocator counters.
    unsafe { vf_mlx_memory(&mut active, &mut peak, &mut cache) };
    Some([vm.phys_footprint, active])
}

/// Fast live host memory headroom and XNU VM pressure level `(reclaimable_bytes, pressure)`.
pub fn live_memory_pressure() -> Option<(u64, u64)> {
    let system = system_vm(host())?;
    let available = available_bytes(&system);
    let pressure = int_sysctl(c"kern.memorystatus_vm_pressure_level")? as u64;
    (available > 0).then_some((available, pressure))
}

/// Fast live MLX GPU allocation `(active + cache, recommended_max_working_set_bytes)`.
pub fn live_metal_headroom() -> Option<(u64, u64)> {
    static RECOMMENDED: OnceLock<Option<u64>> = OnceLock::new();
    let recommended = (*RECOMMENDED.get_or_init(|| metal_size(c"recommendedMaxWorkingSetSize")))?;
    let (mut active, mut peak, mut cache) = (0_u64, 0_u64, 0_u64);
    // SAFETY: vf_mlx_memory synchronously writes the three MLX allocator counters.
    unsafe { vf_mlx_memory(&mut active, &mut peak, &mut cache) };
    (recommended > 0).then_some((active.saturating_add(cache), recommended))
}

#[doc(hidden)]
pub fn wired_limits() -> Option<[u64; 4]> {
    let recommended = metal_size(c"recommendedMaxWorkingSetSize")?;
    let (available, pressure) = live_memory_pressure()?;
    let override_mb = int_sysctl(c"iogpu.wired_limit_mb")?.max(0) as u64;
    (recommended > 0 && available > 0).then_some([
        recommended,
        available,
        pressure,
        override_mb << 20,
    ])
}

unsafe extern "C" {
    static vm_kernel_page_size: libc::vm_size_t;
    fn MTLCreateSystemDefaultDevice() -> *mut c_void;
    fn sel_registerName(name: *const c_char) -> *mut c_void;
    fn objc_msgSend(receiver: *mut c_void, selector: *mut c_void) -> u64;
    fn vf_mlx_memory(active: *mut u64, peak: *mut u64, cache: *mut u64);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_uses_darwin_task_vm_info() {
        let baseline = Memory::sample();
        let (vm, count) = task_vm().expect("TASK_VM_INFO available");
        assert!(count >= TASK_VM_INFO_REV3_COUNT);
        assert!(baseline.rss_bytes > 0);
        assert!(baseline.rss_peak_bytes >= baseline.rss_bytes);
        assert!(baseline.footprint_bytes > 0);
        assert!(baseline.footprint_peak_bytes >= baseline.footprint_bytes);
        let vm_peak = vm.ledger_phys_footprint_peak as u64;
        assert!(vm_peak >= baseline.footprint_bytes);
        assert_eq!(baseline.system_vm_page_size_bytes, unsafe {
            libc::sysconf(libc::_SC_PAGESIZE) as u64
        });

        let next = Memory::sample();
        assert!(next.rss_bytes > 0);
        assert!(next.footprint_peak_bytes >= baseline.footprint_peak_bytes);
    }

    #[test]
    fn memory_serializes_all_counter_names_and_values() {
        let memory = Memory {
            rss_bytes: 1,
            rss_peak_bytes: 2,
            footprint_bytes: 3,
            footprint_peak_bytes: 4,
            metal_allocated_bytes: 5,
            mlx_active_bytes: 6,
            mlx_peak_bytes: 7,
            mlx_cache_bytes: 8,
            system_vm_page_size_bytes: 9,
            system_page_ins: 10,
            system_page_outs: 11,
            system_swap_ins: 12,
            system_swap_outs: 13,
            system_swap_used_bytes: 14,
            system_compressor_pages: 15,
            system_pressure_level: 16,
        };
        assert_eq!(
            serde_json::to_value(memory).unwrap(),
            serde_json::json!({
                "rss_bytes": 1,
                "rss_peak_bytes": 2,
                "footprint_bytes": 3,
                "footprint_peak_bytes": 4,
                "metal_allocated_bytes": 5,
                "mlx_active_bytes": 6,
                "mlx_peak_bytes": 7,
                "mlx_cache_bytes": 8,
                "system_vm_page_size_bytes": 9,
                "system_page_ins": 10,
                "system_page_outs": 11,
                "system_swap_ins": 12,
                "system_swap_outs": 13,
                "system_swap_used_bytes": 14,
                "system_compressor_pages": 15,
                "system_pressure_level": 16,
            })
        );
    }

    #[test]
    fn wired_limits_report_valid_bytes_and_pressure_when_available() {
        if let Some([recommended, available, pressure, override_bytes]) = wired_limits() {
            let page = page_size();
            assert!(recommended > 0);
            assert!(available >= page);
            assert_eq!(available % page, 0);
            assert!(i32::try_from(pressure).is_ok());
            assert_eq!(override_bytes % (1 << 20), 0);
            assert!(override_bytes <= (i32::MAX as u64) << 20);
        }
    }
}
