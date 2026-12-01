#include "qsa_native.hpp"

#include <cassert>
#include <string_view>

int main(int argc, char** argv) {
    namespace mx = mlx::core;
    using namespace vf::qsa_native;

    mx::set_default_device(mx::Device::cpu);
    const auto bf16 = mx::zeros({32, 1}, mx::bfloat16);
    const auto fp16 = mx::zeros({32, 1}, mx::float16);
    const auto fp32 = mx::zeros({32, 1}, mx::float32);
    const auto short_bf16 = mx::zeros({31, 1}, mx::bfloat16);

    assert(mode(nullptr) == Mode::automatic);
    assert(mode("0") == Mode::portable);
    assert(mode("1") == Mode::native);
    assert(mode("invalid") == Mode::portable);
    assert(candidate_route(Mode::automatic, true, bf16, bf16, bf16, bf16, bf16) == Route::nax);
    assert(candidate_route(Mode::automatic, false, bf16, bf16, bf16, bf16, bf16) == Route::portable);
    assert(candidate_route(Mode::automatic, true, fp16, fp16, fp16, fp16, fp16) == Route::portable);
    assert(candidate_route(Mode::automatic, true, bf16, bf16, bf16, fp16, fp16) == Route::portable);
    assert(candidate_route(Mode::automatic, true, short_bf16, bf16, bf16, bf16, bf16) ==
           Route::portable);
    assert(candidate_route(Mode::portable, true, bf16, bf16, bf16, bf16, bf16) == Route::portable);
    assert(candidate_route(Mode::native, true, bf16, bf16, bf16, bf16, bf16) == Route::nax);
    assert(candidate_route(Mode::native, false, bf16, bf16, bf16, bf16, bf16) == Route::metal);
    assert(candidate_route(Mode::native, true, fp16, fp16, fp16, fp16, fp16) == Route::metal);
    assert(candidate_route(Mode::native, true, bf16, fp32, bf16, bf16, bf16) == Route::portable);
    assert(candidate_route(Mode::native, true, bf16, bf16, fp16, bf16, bf16) == Route::portable);
    assert(candidate_route(Mode::native, true, bf16, bf16, bf16, bf16, fp16) == Route::portable);
    assert(candidate_route(Mode::native, true, bf16, bf16, bf16, fp32, fp32) == Route::portable);
    assert(route(bf16, bf16, bf16, bf16, bf16) == Route::portable);

    if (argc == 2 && std::string_view(argv[1]) == "--without-omlx") {
        assert(vf::omlx_qsa::kernel_root().empty());
        assert(!native_available(mx::Device::gpu, Route::nax, mx::bfloat16, mx::bfloat16));
        assert(!native_available(mx::Device::gpu, Route::metal, mx::float16, mx::float16));
    }
}
