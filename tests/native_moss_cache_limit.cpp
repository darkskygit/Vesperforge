#include "moss_cache_limit.hpp"

#include <mlx/device.h>
#include <mlx/ops.h>
#include <mlx/transforms.h>

#include <array>
#include <iostream>
#include <optional>
#include <stdexcept>

namespace mx = mlx::core;
using vf::moss::MossCacheLimit;

namespace {

constexpr size_t mib = 1 << 20;
constexpr size_t target = 4 * 1024 * mib;

size_t current_limit() {
    const size_t previous = mx::set_cache_limit(0);
    mx::set_cache_limit(previous);
    return previous;
}

bool expect(const char* label, size_t expected) {
    const size_t actual = current_limit();
    std::cout << (actual == expected ? "PASS " : "FAIL ") << label
              << " expected=" << expected << " actual=" << actual << '\n';
    return actual == expected;
}

void interrupted_run() {
    const MossCacheLimit limit(target);
    throw std::runtime_error("run initialization failed");
}

}  // namespace

int main() {
    bool pass = true;
    const size_t original = current_limit();
    for (const size_t caller_limit : std::array{2 * target, 256 * mib, size_t{0}}) {
        mx::set_cache_limit(caller_limit);
        {
            const MossCacheLimit limit(target);
            pass &= expect("retain the tighter cache limit", std::min(target, caller_limit));
        }
        pass &= expect("restore the caller cache limit", caller_limit);
        try {
            interrupted_run();
        } catch (const std::runtime_error&) {
            pass &= expect("restore after initialization failure", caller_limit);
        }
    }
    mx::set_cache_limit(2 * target);
    std::optional<MossCacheLimit> first(std::in_place, target);
    std::optional<MossCacheLimit> second(std::in_place, target / 2);
    first.reset();
    pass &= expect("retain the surviving run limit", target / 2);
    second.reset();
    pass &= expect("restore after out-of-order destruction", 2 * target);

    // Inactive clamp_base_limit lowers higher limits and never raises tighter ones.
    mx::set_cache_limit(2 * target);
    MossCacheLimit::clamp_base_limit(target);
    pass &= expect("clamp_base_limit lowers higher inactive limit", target);
    mx::set_cache_limit(256 * mib);
    MossCacheLimit::clamp_base_limit(target);
    pass &= expect("clamp_base_limit preserves tighter inactive limit", 256 * mib);

    // Inactive exchange_base_limit updates and returns the previous limit.
    const size_t prev_inactive = MossCacheLimit::exchange_base_limit(2 * target);
    pass &= prev_inactive == 256 * mib;
    pass &= expect("exchange_base_limit sets inactive limit", 2 * target);

    // Active MossCacheLimit coordinates with exchange_base_limit and restores the updated base.
    {
        const MossCacheLimit run(target);
        pass &= expect("active MossCacheLimit applies target", target);
        const size_t p1 = MossCacheLimit::exchange_base_limit(3 * target);
        pass &= p1 == 2 * target;
        pass &= expect("exchange_base_limit above target keeps active tighter target", target);
        const size_t p2 = MossCacheLimit::exchange_base_limit(256 * mib);
        pass &= p2 == 3 * target;
        pass &= expect("exchange_base_limit below target tightens immediately", 256 * mib);
        const size_t p3 = MossCacheLimit::exchange_base_limit(3 * target);
        pass &= p3 == 256 * mib;
        pass &= expect("exchange_base_limit back above target restores active target", target);
    }
    pass &= expect("destruction restores updated base limit instead of stale one", 3 * target);

    // Active MossCacheLimit coordinates with clamp_base_limit.
    mx::set_cache_limit(2 * target);
    {
        const MossCacheLimit run(target);
        MossCacheLimit::clamp_base_limit(512 * mib);
        pass &= expect("clamp_base_limit below target tightens immediately", 512 * mib);
        MossCacheLimit::clamp_base_limit(target);
        pass &= expect("clamp_base_limit never raises tighter updated base", 512 * mib);
    }
    pass &= expect("destruction restores clamped base limit", 512 * mib);

    // Known tighter base limit avoids calling set_cache_limit(0) and flushing the cache pool.
    mx::set_default_device(mx::Device::gpu);
    MossCacheLimit::exchange_base_limit(2 * target);
    {
        auto a = mx::ones({2048, 2048}, mx::float32);
        auto b = mx::add(a, mx::array(1.0f));
        mx::eval(b);
    }
    mx::synchronize();
    const size_t cache_before = mx::get_cache_memory();
    MossCacheLimit::clamp_base_limit(3 * target);
    const size_t cache_after = mx::get_cache_memory();
    const bool no_flush = cache_before > 0 && cache_after == cache_before;
    std::cout << (no_flush ? "PASS " : "FAIL ") << "clamp_base_limit preserves MLX cache pool"
              << " before=" << cache_before << " after=" << cache_after << '\n';
    pass &= no_flush;
    mx::set_cache_limit(4 * target);
    MossCacheLimit::clamp_base_limit(3 * target);
    pass &= expect("clamp_base_limit skips FFI when known base limit is already tighter", 4 * target);
    MossCacheLimit::exchange_base_limit(2 * target);
    mx::clear_cache();

    mx::set_cache_limit(original);
    return pass ? 0 : 1;
}
