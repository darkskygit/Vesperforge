#include "moss_cache_limit.hpp"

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
    mx::set_cache_limit(original);
    return pass ? 0 : 1;
}
