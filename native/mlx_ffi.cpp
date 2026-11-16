#include <mlx/memory.h>
#include <mlx/stream.h>
#include <os/signpost.h>

#include <cstdint>

extern "C" void vf_mlx_memory(uint64_t* active, uint64_t* peak, uint64_t* cache) noexcept {
    try {
        *active = mlx::core::get_active_memory();
        *peak = mlx::core::get_peak_memory();
        *cache = mlx::core::get_cache_memory();
    } catch (...) {
        // Leave unavailable counters at zero.
    }
}

extern "C" bool vf_bench_set_cache_limit(uint64_t limit) noexcept {
    try {
        mlx::core::set_cache_limit(limit);
        return mlx::core::set_cache_limit(limit) == limit;
    } catch (...) {
        return false;
    }
}

extern "C" bool vf_bench_exchange_cache_limit(uint64_t limit, uint64_t* previous) noexcept {
    if (!previous) {
        return false;
    }
    try {
        *previous = mlx::core::set_cache_limit(limit);
        return true;
    } catch (...) {
        return false;
    }
}

extern "C" bool vf_bench_switch_cache_limit(uint64_t limit) noexcept {
    try {
        mlx::core::synchronize();
        mlx::core::clear_cache();
        return vf_bench_set_cache_limit(limit);
    } catch (...) {
        return false;
    }
}

extern "C" void vf_bench_flash_phase(bool decode, bool begin) noexcept {
    static const os_log_t log = os_log_create("org.vesperforge.signpost", OS_LOG_CATEGORY_POINTS_OF_INTEREST);
    static thread_local os_signpost_id_t phase_id = OS_SIGNPOST_ID_INVALID;
    if (begin) {
        phase_id = os_signpost_id_generate(log);
    }
    if (decode) {
        if (begin) {
            os_signpost_interval_begin(log, phase_id, "Decode");
        } else {
            os_signpost_interval_end(log, phase_id, "Decode");
        }
    } else if (begin) {
        os_signpost_interval_begin(log, phase_id, "Prefill");
    } else {
        os_signpost_interval_end(log, phase_id, "Prefill");
    }
}

extern "C" bool vf_glm_wired_exchange(uint64_t requested, uint64_t* previous) noexcept {
    try {
        mlx::core::synchronize(mlx::core::default_stream(mlx::core::Device::gpu));
        *previous = mlx::core::set_wired_limit(requested);
        return true;
    } catch (...) {
        return false;
    }
}
