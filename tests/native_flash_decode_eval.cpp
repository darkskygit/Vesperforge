#include "flash_decode_eval.hpp"
#include "text_readout.hpp"

#include <cassert>
#include <cstdlib>

namespace mx = mlx::core;
namespace decode = vf::flash_decode_eval;

int main() {
    mx::set_default_device(mx::Device::cpu);

    assert(decode::group_size("", 48) == 1);
    assert(decode::group_size("0", 48) == 1);
    assert(decode::group_size("4x", 48) == 1);
    assert(decode::group_size("49", 48) == 1);
    assert(decode::group_size("8", 48) == 8);
    assert(decode::group_size("all", 48) == 48);
    assert(!decode::boundary(7, 48, 8));
    assert(decode::boundary(8, 48, 8));
    assert(!decode::boundary(48, 48, 8));

    unsetenv("VESPERFORGE_FLASH_DECODE_ASYNC_STRIDE");
    assert(decode::eager_stride_from_env(1, /*ultra_gpu=*/false) == 12);
    assert(decode::eager_stride_from_env(2, /*ultra_gpu=*/false) == 12);
    assert(decode::eager_stride_from_env(3, /*ultra_gpu=*/false) == 3);
    assert(decode::eager_stride_from_env(4, /*ultra_gpu=*/false) == 3);
    assert(decode::eager_stride_from_env(8, /*ultra_gpu=*/false) == 3);
    assert(decode::eager_stride_from_env(1, /*ultra_gpu=*/true) == 3);
    assert(decode::eager_stride_from_env(2, /*ultra_gpu=*/true) == 3);

    int submissions = 0;
    for (int layer = 0; layer < 48; ++layer) {
        submissions += decode::eager_boundary(
            layer, 48, decode::eager_stride_from_env(2, /*ultra_gpu=*/false));
    }
    assert(submissions == 6);
    assert(!decode::eager_boundary(47, 48, decode::eager_stride_from_env(2, /*ultra_gpu=*/false)));

    int submissions_40 = 0;
    for (int layer = 0; layer < 40; ++layer) {
        submissions_40 += decode::eager_boundary(
            layer, 40, decode::eager_stride_from_env(1, /*ultra_gpu=*/false));
    }
    assert(submissions_40 == 5);

    int batch_48 = 0;
    for (int layer = 0; layer < 48; ++layer) {
        batch_48 += decode::eager_boundary(
            layer, 48, decode::eager_stride_from_env(4, /*ultra_gpu=*/false));
    }
    assert(batch_48 == 20);

    setenv("VESPERFORGE_FLASH_DECODE_ASYNC_STRIDE", "12", 1);
    assert(decode::eager_stride_from_env(4, /*ultra_gpu=*/false) == 12);
    assert(decode::eager_stride_from_env(1, /*ultra_gpu=*/true) == 12);
    assert(decode::eager_stride_from_env(4, /*ultra_gpu=*/true) == 12);
    setenv("VESPERFORGE_FLASH_DECODE_ASYNC_STRIDE", "3", 1);
    assert(decode::eager_stride_from_env(1, /*ultra_gpu=*/false) == 3);
    unsetenv("VESPERFORGE_FLASH_DECODE_ASYNC_STRIDE");

    {
        decode::Pending pending(48, true);
        auto x = mx::arange(3);
        std::optional<mx::array> first_root = x + 1;
        pending.keep(first_root);
        auto hidden = x + 2;
        mx::async_eval(hidden);
        std::optional<mx::array> second_root = hidden + 3;
        pending.keep(second_root);
        auto final = hidden + 4;
        pending.eval(final);
        assert(first_root->is_available() && !first_root->has_primitive());
        assert(second_root->is_available() && !second_root->has_primitive());
        assert(final.data<int>()[2] == 8);
        decode::counts.verified_cache_arrays = 0;
    }

    for (bool verify : {false, true}) {
        decode::Pending pending(8, verify);
        std::optional<mx::array> state = mx::arange(3) + 1;
        assert(!state->is_available());
        pending.keep(state);
        pending.eval(mx::arange(2));
        assert(state->is_available() && !state->has_primitive());

        state = *state + 5;
        pending.keep(state);
        auto scores = mx::astype(mx::array({-9, 3, 0, 3}), mx::bfloat16);
        std::vector<float> logits(4);
        int barriers = 0;
        auto eval = [&](const auto&... outputs) {
            ++barriers;
            pending.eval(outputs...);
        };
        assert(vf::read_text_scores(scores, logits, eval) == 1);
        assert(barriers == 1 && logits[3] == 3);
        assert(state->is_available() && !state->has_primitive());

        state = *state + 1;
        pending.keep(state);
        assert(vf::read_text_scores(scores, {}, eval) == 1);
        assert(barriers == 2);
        assert(state->is_available() && !state->has_primitive());
    }
    assert(decode::counts.verified_cache_arrays == 3);
}
