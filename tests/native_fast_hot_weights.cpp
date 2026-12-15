// Build and run (links native/mlx_ffi.cpp for vf_mlx_use_nax_tf32 checks):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative -I"$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" tests/native_fast_hot_weights.cpp native/mlx_ffi.cpp \
//     -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -framework Foundation -framework Metal \
//     -framework Accelerate -o /tmp/native_fast_hot_weights && /tmp/native_fast_hot_weights
#include "glm_batch.hpp"
#include "weights_fixture.hpp"

#include <atomic>
#include <cassert>
#include <cstdlib>
#include <iostream>
#include <thread>

extern "C" bool vf_mlx_is_nax_available() noexcept;
extern "C" bool vf_mlx_use_nax_tf32() noexcept;

namespace {
using namespace vf;

void insert_pack(Weights& weights, const std::string& prefix, const std::vector<Array>& pack) {
    weights.tensors.emplace(prefix + ".weight", pack[0]);
    weights.tensors.emplace(prefix + ".scales", pack[1]);
    weights.tensors.emplace(prefix + ".biases", pack[2]);
}

void check_routing() {
    unsetenv("VESPERFORGE_FAST_HOT_WEIGHTS");
    Weights weights;
    weights.defaults = {128, 8};
    weights.has_fast_hot_weights = true;
    const auto dense = mx::sin(mx::reshape(mx::arange(16 * 128, mx::float32), {16, 128}) * 0.121f);
    const auto exact_pack = mx::quantize(dense, 128, 8);
    insert_pack(weights, "hot", exact_pack);
    insert_pack(weights, "head", exact_pack);
    for (int bits : {4, 5, 6}) {
        const auto fast_pack = mx::quantize(dense, 64, bits);
        for (const auto* suffix : {".weight", ".scales", ".biases"}) {
            weights.tensors.erase(std::string("hot.fast") + suffix);
        }
        insert_pack(weights, "hot.fast", fast_pack);

        for (int rows : {1, 2, 4, 5}) {
            const auto x = mx::cos(mx::reshape(mx::arange(rows * 128, mx::float32), {rows, 128}) * 0.2f);
            const auto exact = mx::quantized_matmul(x, exact_pack[0], exact_pack[1], exact_pack[2],
                                                    true, 128, 8);
            const auto fast = mx::quantized_matmul(x, fast_pack[0], fast_pack[1], fast_pack[2],
                                                   true, 64, bits);
            assert(!mx::array_equal(exact, fast).item<bool>());
            const auto before = fast_hot_weight_calls;
            const auto check = [&](bool decode, bool allow, bool expect_fast) {
                const auto count = fast_hot_weight_calls;
                const DecodeHotWeightsScope scope(weights, decode, rows, allow);
                auto out = weights.linear(x, "hot");
                assert(mx::array_equal(out, expect_fast ? fast : exact).item<bool>());
                assert(mx::array_equal(weights.linear(x, "head"), exact).item<bool>());
                assert(fast_hot_weight_calls == count + expect_fast);
            };

            check(false, true, false);
            check(true, true, rows <= 4);
            check(true, false, false);
            // Under an active Plan::exact scope, VESPERFORGE_FAST_HOT_WEIGHTS=1 must never
            // bypass exact routing even if the caller passes allow=true.
            setenv("VESPERFORGE_FAST_HOT_WEIGHTS", "1", 1);
            {
                precision::Context exact_ctx;
                exact_ctx.plan = precision::exact;
                exact_ctx.phase = precision::Phase::decode;
                const precision::Scope exact_scope(exact_ctx);
                check(true, true, false);
            }
            {
                precision::Context lossy_ctx;
                lossy_ctx.plan = bits == 6 ? precision::w_hot_hi6
                                           : (bits == 5 ? precision::w_hot_hi5 : precision::w_hot_hi4);
                lossy_ctx.phase = precision::Phase::decode;
                const precision::Scope lossy_scope(lossy_ctx);
                check(true, true, rows <= 4);
            }
            unsetenv("VESPERFORGE_FAST_HOT_WEIGHTS");
            assert(mx::array_equal(weights.linear(x, "hot"), exact).item<bool>());
            assert(fast_hot_weight_calls == before + (rows <= 4 ? 2 : 0));
        }

        const auto x = mx::ones({4, 128});
        const auto before = fast_hot_weight_calls;
        {
            const DecodeHotWeightsScope scope(weights, true, 4, true);
            auto result = glm53::batch_linear(weights, "hot", x, glm53::ProjectionFamily::kda);
            auto reference = mx::quantized_matmul(mx::expand_dims(x, 1), mx::expand_dims(fast_pack[0], 0),
                                                   mx::expand_dims(fast_pack[1], 0),
                                                   mx::expand_dims(fast_pack[2], 0), true, 64, bits);
            assert(mx::array_equal(result, mx::squeeze(reference, 1)).item<bool>());
            const auto other = vf::test::make_weights_variant(weights);
            assert(other.has_fast_hot_weights && other.has("hot.fast.weight"));
            assert(!other.has_fast("hot"));
            {
                const DecodeHotWeightsScope prefill(weights, false, 1, true);
                assert(!weights.has_fast("hot"));
            }
            assert(weights.has_fast("hot"));
        }
        assert(!weights.has_fast("hot"));
        assert(fast_hot_weight_calls == before + 1);
    }
}

void check_mla_absorption() {
    using namespace glm53;
    Weights w;
    w.defaults = {64, 8};
    w.has_fast_hot_weights = true;
    const auto prefix = layer_name(3) + ".self_attn.";
    const auto dense = mx::reshape(
        mx::sin(mx::arange(heads * 2 * q_dim * rank, mx::float32) * 0.0083f),
        {heads * 2 * q_dim, rank});
    const auto exact = mx::quantize(dense, 64, 8);
    const auto fast = mx::quantize(dense, 64, 6);
    insert_pack(w, prefix + "kv_b_proj", exact);
    insert_pack(w, prefix + "kv_b_proj.fast", fast);
    w.tensors.emplace(prefix + "indexer.k_norm.weight", mx::ones({index_dim}));
    w.tensors.emplace(prefix + "indexer.k_norm.bias", mx::zeros({index_dim}));
    const auto q = mx::ones({heads, 1, q_dim});
    const auto latent = mx::cos(mx::reshape(mx::arange(rank, mx::float32), {1, rank}) * 0.17f);
    const auto pool = mx::zeros({1, index_dim});
    Parameters params;
    const auto run = [&](bool decoding) {
        const DecodeHotWeightsScope scope(w, decoding, 1, true);
        Cache cache;
        return advance_mla(w, params, 3, prefix, q, latent, pool, pool, cache, false, 1, false, decoding, [] {
            throw std::logic_error("one-row MLA should use dense attention");
            return std::pair{mx::zeros({1}), mx::zeros({1})};
        });
    };
    const auto ref = [&](const std::vector<Array>& pack, int bits) {
        const auto decoded = mx::reshape(mx::dequantize(pack[0], pack[1], pack[2], 64, bits),
                                         {heads, 2 * q_dim, rank});
        const auto values = mx::slice(decoded, {0, q_dim, 0}, {heads, 2 * q_dim, rank});
        return mx::reshape(mx::matmul(latent, mx::swapaxes(values, -1, -2)), {1, heads * q_dim});
    };
    const auto before = fast_hot_weight_calls;
    const auto original = run(false);
    assert(fast_hot_weight_calls == before);
    assert(mx::allclose(original, ref(exact, 8), 1e-4, 1e-4).item<bool>());
    const auto approximate = run(true);
    assert(fast_hot_weight_calls == before + 1);
    assert(mx::allclose(approximate, ref(fast, 6), 1e-4, 1e-4).item<bool>());
    assert(!mx::allclose(approximate, original, 1e-4, 1e-4).item<bool>());
    assert(mx::array_equal(run(false), original).item<bool>());
    assert(fast_hot_weight_calls == before + 1);
}

void check_flash_routed_kernel() {
    namespace moe = flash_decode_moe;
    const auto make = [](int n, int k, int group, int bits, bool expert = false) {
        auto quantized = mx::quantize(mx::full({n, k}, 0.015625f, mx::bfloat16), group, bits);
        if (expert) {
            for (auto& arr : quantized) {
                arr = mx::expand_dims(arr, 0);
            }
        }
        return moe::Projection{quantized[0], quantized[1], quantized[2]};
    };
    const auto gate = make(moe::intermediate, moe::width, 64, 4, true);
    const auto down = make(moe::width, moe::intermediate, 64, 4, true);
    const auto shared = make(moe::intermediate, moe::width, 128, 8);
    const moe::Plan plan{gate, gate, down, shared, shared,
                         make(moe::width, moe::intermediate, 128, 8),
                         make(1, moe::width, 64, 8), false};
    const auto x = mx::full({4, moe::width}, 0.03125f, mx::bfloat16);
    const auto ids = mx::zeros({4, moe::top_k}, mx::uint32);
    const auto scores = mx::full({4, moe::top_k}, 0.0625f, mx::bfloat16);
    const auto act = moe::activate(plan, x, ids, false);
    const auto full_act = moe::activate(plan, x, ids);
    assert(mx::array_equal(act, mx::slice(full_act, {0, 0}, {4, moe::top_k * moe::intermediate}))
               .item<bool>());
    const auto actual = moe::combine(plan, act, ids, scores, false);
    const auto inputs = mx::reshape(act, {4, moe::top_k, 1, moe::intermediate});
    const auto routes = mx::gather_qmm(inputs, down.packed, down.scales, down.biases,
                                       std::nullopt, ids, true, 64, 4);
    const auto reference = mx::sum(mx::squeeze(routes, -2) * mx::expand_dims(scores, -1), 1);
    assert(mx::array_equal(actual, reference).item<bool>());
    const auto exact = moe::combine(plan, full_act, ids, scores);
    const auto shared_input = mx::slice(full_act, {0, moe::top_k * moe::intermediate},
                                         {4, (moe::top_k + 1) * moe::intermediate});
    const auto selector = mx::slice(full_act, {0, (moe::top_k + 1) * moe::intermediate},
                                     {4, (moe::top_k + 1) * moe::intermediate + 1});
    const auto& shared_down = *plan.shared_down;
    const auto shared_out = mx::quantized_matmul(shared_input, shared_down.packed, shared_down.scales,
                                                 shared_down.biases, true, 128, 8);
    assert(mx::array_equal(exact, reference + mx::sigmoid(selector) * shared_out).item<bool>());
}
void check_tf32_scope_isolation() {
    // Thread-local ScopedUpdate must not leak across concurrent threads and must never
    // perturb vf_mlx_use_nax_tf32(), which reports the process baseline for snapshot dialects.
    const char* env = std::getenv("MLX_ENABLE_TF32");
    const bool expected_nax_tf32 = vf_mlx_is_nax_available() && (!env || std::atoi(env) != 0);
    const int baseline = mx::config::get("MLX_ENABLE_TF32", 1);
    const int flipped = baseline == 0 ? 1 : 0;
    assert(vf_mlx_use_nax_tf32() == expected_nax_tf32);
    {
        const mx::config::ScopedUpdate local_flip(mx::config::ConfigDict{{"MLX_ENABLE_TF32", flipped}});
        assert(mx::config::get("MLX_ENABLE_TF32", 1) == flipped);
        assert(vf_mlx_use_nax_tf32() == expected_nax_tf32);
    }
    std::atomic<bool> entered{false};
    std::atomic<bool> release{false};
    std::thread worker([&] {
        const mx::config::ScopedUpdate scoped(mx::config::ConfigDict{{"MLX_ENABLE_TF32", flipped}});
        assert(mx::config::get("MLX_ENABLE_TF32", 1) == flipped);
        assert(vf_mlx_use_nax_tf32() == expected_nax_tf32);
        entered.store(true, std::memory_order_release);
        while (!release.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
    });
    while (!entered.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    assert(mx::config::get("MLX_ENABLE_TF32", 1) == baseline);
    assert(vf_mlx_use_nax_tf32() == expected_nax_tf32);
    release.store(true, std::memory_order_release);
    worker.join();
    assert(mx::config::get("MLX_ENABLE_TF32", 1) == baseline);
    assert(vf_mlx_use_nax_tf32() == expected_nax_tf32);
}
}

int main() {
    // Match GLM's exact FP32 policy on Apple M5 NAX (where MLX otherwise defaults float32 matmul to TF32).
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    mx::set_default_device(mx::Device::cpu);
    check_routing();
    mx::set_default_device(mx::Device::gpu);
    check_routing();
    check_mla_absorption();
    check_flash_routed_kernel();
    check_tf32_scope_isolation();
    std::cout << "fast hot weight routing passed on CPU and Metal\n";
}
