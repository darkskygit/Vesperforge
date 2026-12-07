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
    const auto two_bf16 = mx::zeros({2, 1}, mx::bfloat16);
    const auto one_bf16 = mx::zeros({1, 1}, mx::bfloat16);

    assert(mode(nullptr) == Mode::automatic);
    assert(mode("0") == Mode::portable);
    assert(mode("1") == Mode::native);
    assert(mode("invalid") == Mode::portable);
    assert(candidate_route(Mode::automatic, true, bf16, bf16, bf16, bf16, bf16) == Route::nax);
    assert(candidate_route(Mode::automatic, false, bf16, bf16, bf16, bf16, bf16) == Route::metal);
    assert(candidate_route(Mode::automatic, true, fp16, fp16, fp16, fp16, fp16) == Route::metal);
    assert(candidate_route(Mode::automatic, true, bf16, bf16, bf16, fp16, fp16) == Route::metal);
    assert(candidate_route(Mode::automatic, true, two_bf16, bf16, bf16, bf16, bf16) == Route::nax);
    assert(candidate_route(Mode::automatic, false, two_bf16, bf16, bf16, bf16, bf16) == Route::metal);
    assert(candidate_route(Mode::automatic, true, one_bf16, bf16, bf16, bf16, bf16) == Route::portable);
    assert(candidate_route(Mode::automatic, false, one_bf16, bf16, bf16, bf16, bf16) == Route::portable);
    assert(candidate_route(Mode::portable, true, bf16, bf16, bf16, bf16, bf16) == Route::portable);
    assert(candidate_route(Mode::portable, false, bf16, bf16, bf16, bf16, bf16) == Route::portable);
    assert(candidate_route(Mode::native, true, bf16, bf16, bf16, bf16, bf16) == Route::nax);
    assert(candidate_route(Mode::native, false, bf16, bf16, bf16, bf16, bf16) == Route::metal);
    assert(candidate_route(Mode::native, true, fp16, fp16, fp16, fp16, fp16) == Route::metal);
    assert(candidate_route(Mode::native, true, bf16, fp32, bf16, bf16, bf16) == Route::portable);
    assert(candidate_route(Mode::native, true, bf16, bf16, fp16, bf16, bf16) == Route::portable);
    assert(candidate_route(Mode::native, true, bf16, bf16, bf16, bf16, fp16) == Route::portable);
    assert(candidate_route(Mode::native, true, bf16, bf16, bf16, fp32, fp32) == Route::portable);
    assert(route(bf16, bf16, bf16, bf16, bf16) == Route::portable);

    if (argc == 2 && (std::string_view(argv[1]) == "--builtin-metal" ||
                      std::string_view(argv[1]) == "--without-omlx")) {
        // Built-in simdgroup sparse GQA qualifies on GPU without external metallibs.
        assert(native_available(mx::Device::gpu, Route::metal, mx::bfloat16, mx::bfloat16, 16));
        assert(native_available(mx::Device::gpu, Route::metal, mx::bfloat16, mx::bfloat16, 24));
    }
}
