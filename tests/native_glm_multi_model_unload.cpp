// Dual GLM probe isolation (A->B vs standalone B) and 20-round 6-step unload barrier tests.
//
// c++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" native/mlx_ffi.cpp native/deepseek41.cpp \
//   native/bailing.cpp native/inkling2.cpp \
//   tests/native_glm_multi_model_unload.cpp -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" \
//   -lmlx -lobjc -framework Foundation -framework Metal -o target/native_glm_multi_model_unload

#include "text.cpp"

#include <array>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

// text.cpp reads image rows through the vision library. This test feeds text only.
const mlx::core::array& vf_vision_embedding_array(const void*) {
    throw std::logic_error("no vision embeddings in this test");
}

extern "C" bool vf_device_sync_all_streams() noexcept;
extern "C" bool vf_device_clear_cache() noexcept;
extern "C" void vf_device_purge_tls_caches() noexcept;
extern "C" void vf_mlx_memory(uint64_t* active, uint64_t* peak, uint64_t* cache) noexcept;

namespace {
namespace mx = mlx::core;
namespace glm = vf::glm53;
namespace precision = vf::precision;
using vf::Array;
using vf::Weights;

int failures = 0;
char error[1024];

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what.c_str());
        ++failures;
    }
}

void ok_status(int status) {
    if (status != 0) {
        throw std::runtime_error(error);
    }
}

uint64_t mismatches(const Array& a, const Array& b) {
    if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
        return ~uint64_t{0};
    }
    const auto bits = a.itemsize() == 2 ? mx::uint16 : mx::uint32;
    return mx::sum(mx::astype(mx::not_equal(mx::view(a, bits), mx::view(b, bits)), mx::int32))
        .item<int>();
}

bool same(const Array& a, const Array& b) {
    return mismatches(a, b) == 0;
}

Array normal(mx::Shape shape, uint64_t seed, float scale = 1.f, mx::Dtype dtype = mx::bfloat16) {
    return mx::astype(mx::random::normal(shape, mx::float32, 0.f, scale, mx::random::key(seed)), dtype);
}

void insert_packed(Weights& w, const std::string& prefix, int out, int in, int bits, uint64_t seed) {
    const int groups = in / 64;
    auto weight = mx::random::bits({out, in * bits / 32}, 4, mx::random::key(seed));
    auto scales = mx::astype(
        mx::random::uniform(Array(0.02f / (1 << bits)), Array(0.08f / (1 << bits)),
                            {out, groups}, mx::float32, mx::random::key(seed + 1)),
        mx::bfloat16);
    auto biases = mx::astype(mx::astype(scales, mx::float32) * (-0.5f * ((1 << bits) - 1)),
                             mx::bfloat16);
    mx::eval(weight, scales, biases);
    w.tensors.emplace(prefix + ".weight", weight);
    w.tensors.emplace(prefix + ".scales", scales);
    w.tensors.emplace(prefix + ".biases", biases);
    w.overrides.emplace(prefix, vf::Quant{64, bits});
}

void populate_glm_probe_weights(Weights& w, uint64_t seed, mx::Dtype dtype) {
    w.defaults = {64, 4};
    const auto hc_prefix = glm::layer_name(0) + ".hc_attn_";
    w.tensors.emplace(hc_prefix + "fn", normal({24, 16384}, seed + 1, 0.02f, dtype));
    w.tensors.emplace(hc_prefix + "scale", mx::astype(Array({0.6f, 0.8f, 1.1f}), dtype));
    w.tensors.emplace(hc_prefix + "base", normal({24}, seed + 2, 0.5f, dtype));
    w.tensors.emplace(glm::layer_name(0) + ".input_layernorm.weight",
                      mx::astype(mx::add(normal({glm::hidden}, seed + 3, 0.1f, mx::float32), Array(1.f)),
                                 dtype));

    const auto kda_prefix = glm::layer_name(0) + ".self_attn.";
    constexpr int w_kda = glm::heads * glm::kda_dim;
    for (const auto* conv : {"q_conv1d", "k_conv1d", "v_conv1d"}) {
        w.tensors.emplace(kda_prefix + conv + ".weight",
                          normal({w_kda, 1, 4}, seed + 10, 0.5f, dtype));
    }
    w.tensors.emplace(kda_prefix + "A_log", normal({glm::heads}, seed + 13, 0.5f, mx::float32));
    w.tensors.emplace(kda_prefix + "dt_bias", normal({w_kda}, seed + 14, 0.5f, mx::float32));
    w.tensors.emplace(kda_prefix + "o_norm.weight", normal({glm::kda_dim}, seed + 15, 0.5f, dtype));

    const auto mla_prefix = glm::layer_name(3) + ".self_attn.";
    constexpr int q_rank = 2048;
    insert_packed(w, mla_prefix + "q_a_proj", q_rank, glm::hidden, 8, seed + 20);
    insert_packed(w, mla_prefix + "q_b_proj", glm::heads * glm::q_dim, q_rank, 8, seed + 22);
    insert_packed(w, mla_prefix + "kv_a_proj_with_mqa", glm::rank, glm::hidden, 8, seed + 24);
    insert_packed(w, mla_prefix + "kv_b_proj", glm::heads * 2 * glm::q_dim, glm::rank, 8, seed + 26);
    insert_packed(w, mla_prefix + "o_proj", glm::hidden, glm::heads * glm::q_dim, 8, seed + 28);
    insert_packed(w, mla_prefix + "indexer.wk", glm::index_dim, glm::hidden, 8, seed + 30);
    insert_packed(w, mla_prefix + "indexer.wq_b", glm::index_heads * glm::index_dim, q_rank, 8, seed + 32);
    insert_packed(w, mla_prefix + "indexer.weights_proj", glm::index_heads, glm::hidden, 8, seed + 34);
    w.tensors.emplace(mla_prefix + "q_a_layernorm.weight", normal({q_rank}, seed + 40, 0.1f, dtype));
    w.tensors.emplace(mla_prefix + "kv_a_layernorm.weight", normal({glm::rank}, seed + 41, 0.1f, dtype));
    w.tensors.emplace(mla_prefix + "indexer.k_norm.weight", normal({glm::index_dim}, seed + 42, 0.1f, dtype));
    w.tensors.emplace(mla_prefix + "indexer.k_norm.bias", normal({glm::index_dim}, seed + 43, 0.1f, dtype));
    w.tensors.emplace(mla_prefix + "indexer.index_kpool_compress_gate",
                      normal({glm::index_dim, glm::hidden}, seed + 44, 0.02f, dtype));
    w.tensors.emplace(mla_prefix + "indexer.index_kpool_compress_ape",
                      normal({glm::pool_width, glm::index_dim}, seed + 45, 0.1f, dtype));
    for (const auto& [name, tensor] : w.tensors) {
        mx::eval(tensor);
    }
}

struct ModelOutputs {
    vf::glm_kda_prefill::Plan kda_plan;
    vf::glm_hc_prefill::Status hc_prefill_status;
    vf::glm_hc_decode::Status hc_decode_status;
    glm::MlaHoistStatus mla_hoist_status;
    Array kda_out;
    Array hc_prefill_out;
    Array hc_decode_out;
    Array mla_batch_out;
};

ModelOutputs run_glm_model(uint64_t seed) {
    void* handle = nullptr;
    ok_status(vf_glm_model_new(64, 4, 0, &handle, error, sizeof error));
    auto* model = static_cast<vf::Model*>(handle);
    model->glm->kda_prefill_prework = true;
    populate_glm_probe_weights(model->weights, seed, mx::bfloat16);

    precision::Context ctx = vf::call_context(model, precision::exact, precision::Phase::prefill, nullptr, 0);
    precision::Scope scope(ctx);

    const auto& w = model->weights;
    auto& params = *model->glm;

    // 1. KDA prefill probe and execution
    const auto kda_prefix = glm::layer_name(0) + ".self_attn.";
    const auto& kda_w = glm::kda_conv_weight(w, params, 0, kda_prefix);
    const auto& a_log = w.get(kda_prefix + "A_log");
    const auto& dt_bias = w.get(kda_prefix + "dt_bias");
    const auto& kda_norm = w.get(kda_prefix + "o_norm.weight");
    auto kda_plan = glm::kda_fused_plan(params, kda_w, a_log, dt_bias, kda_norm, mx::bfloat16);

    constexpr int prefill_rows = 64;
    constexpr int channels = glm::heads * glm::kda_dim * 3;
    constexpr int kda_width = glm::heads * glm::kda_dim;
    glm::KdaInput kda_in{
        normal({prefill_rows, channels}, 9001, 0.5f),
        normal({prefill_rows, kda_width}, 9002, 0.5f),
        normal({prefill_rows, glm::heads}, 9003, 0.5f),
        normal({prefill_rows, kda_width}, 9004, 0.5f),
    };
    glm::Cache kda_cache;
    auto kda_out = glm::advance_kda(w, params, 0, kda_prefix, kda_in, mx::bfloat16, kda_cache, nullptr);

    // 2. HC prefill probe and execution
    const auto hc_prefix = glm::layer_name(0) + ".hc_attn_";
    const auto& norm_w = w.get(glm::layer_name(0) + ".input_layernorm.weight");
    const auto res_prefill = normal({prefill_rows, 4, glm::hidden}, 9010, 0.5f);
    const auto* hc_pre_ptr = glm::hyper_prefill_status(w, hc_prefix, res_prefill, norm_w);
    auto hc_pre_status = hc_pre_ptr ? *hc_pre_ptr : vf::glm_hc_prefill::Status{};
    auto branch = [](const Array& h) {
        return mx::astype(mx::multiply(mx::astype(h, mx::float32), Array(0.5f)), mx::bfloat16);
    };
    auto hc_prefill_out = glm::hyper(w, hc_prefix, res_prefill, norm_w, nullptr, branch);

    // 3. HC decode probe and execution
    vf::glm_schedule::Decode decode_sched(32, 8);
    const auto res_decode = normal({2, 4, glm::hidden}, 9020, 0.5f);
    glm::Hidden hc_hidden{res_decode};
    const auto* hc_dec_ptr = glm::hc_decode_v2(w, hc_prefix, hc_hidden, norm_w, &decode_sched);
    auto hc_dec_status = hc_dec_ptr ? *hc_dec_ptr : vf::glm_hc_decode::Status{};
    glm::hyper_decode(w, hc_prefix, hc_hidden, norm_w, &decode_sched, branch);
    auto hc_decode_out = hc_hidden.value();

    // 4. Batch MLA hoist probe and execution
    const auto mla_prefix = glm::layer_name(3) + ".self_attn.";
    glm::prepare_mla_weights(w, params.absorb_key[3], params.absorb_value[3], mla_prefix);
    auto mla_status = glm::mla_hoist_status(w, mla_prefix, *params.absorb_key[3], *params.absorb_value[3]);
    std::vector<std::vector<glm::Cache>> caches(2, std::vector<glm::Cache>(4));
    std::array<std::span<glm::Cache>, 2> spans{caches[0], caches[1]};
    vf::glm_schedule::Decode mla_sched(1 | 8 | 32 | 64, 8);
    auto mla_out = glm::batch_mla(w, params, 3, normal({2, glm::hidden}, 9030, 0.5f), spans, mla_sched);

    mx::eval(kda_out, hc_prefill_out, hc_decode_out, mla_out);

    vf_text_model_free(handle);
    vf_device_purge_tls_caches();
    vf_device_sync_all_streams();
    vf_device_clear_cache();

    return {kda_plan, hc_pre_status, hc_dec_status, mla_status,
            kda_out, hc_prefill_out, hc_decode_out, mla_out};
}

void test_ineligible_a_does_not_lock_out_b() {
    // Model A carries float16 weights that fail dtype guards on all 4 probes.
    Weights w_a;
    glm::Parameters params_a;
    populate_glm_probe_weights(w_a, 100, mx::float16);
    const auto kda_prefix = glm::layer_name(0) + ".self_attn.";
    const auto hc_prefix = glm::layer_name(0) + ".hc_attn_";
    const auto mla_prefix = glm::layer_name(3) + ".self_attn.";
    const auto& kda_w_a = glm::kda_conv_weight(w_a, params_a, 0, kda_prefix);
    const auto& plan_a = glm::kda_fused_plan(
        params_a, kda_w_a, w_a.get(kda_prefix + "A_log"),
        w_a.get(kda_prefix + "dt_bias"), w_a.get(kda_prefix + "o_norm.weight"), mx::float16);
    check(!plan_a.enabled, "ineligible fp16 KDA plan stays disabled");

    const auto res_a = normal({64, 4, glm::hidden}, 101, 0.5f, mx::float16);
    check(glm::hyper_prefill_status(w_a, hc_prefix, res_a,
                                    w_a.get(glm::layer_name(0) + ".input_layernorm.weight")) == nullptr,
          "ineligible fp16 HC prefill status returns nullptr");

    vf::glm_schedule::Decode sched(32, 8);
    glm::Hidden hidden_a{normal({2, 4, glm::hidden}, 102, 0.5f, mx::float16)};
    check(glm::hc_decode_v2(w_a, hc_prefix, hidden_a,
                            w_a.get(glm::layer_name(0) + ".input_layernorm.weight"), &sched) == nullptr,
          "ineligible fp16 HC decode returns nullptr");

    glm::prepare_mla_weights(w_a, params_a.absorb_key[3], params_a.absorb_value[3], mla_prefix);
    check(!glm::mla_hoist_status(w_a, mla_prefix, *params_a.absorb_key[3], *params_a.absorb_value[3]).enabled,
          "ineligible fp16 MLA hoist stays disabled");

    // Model B carries valid bfloat16 weights and must qualify all 4 probes.
    Weights w_b;
    glm::Parameters params_b;
    params_b.kda_prefill_prework = true;
    populate_glm_probe_weights(w_b, 200, mx::bfloat16);
    const auto& kda_w_b = glm::kda_conv_weight(w_b, params_b, 0, kda_prefix);
    const auto& plan_b = glm::kda_fused_plan(
        params_b, kda_w_b, w_b.get(kda_prefix + "A_log"),
        w_b.get(kda_prefix + "dt_bias"), w_b.get(kda_prefix + "o_norm.weight"), mx::bfloat16);
    check(plan_b.enabled, "eligible bf16 KDA plan enables after fp16 model A");

    const auto res_b = normal({64, 4, glm::hidden}, 201, 0.5f, mx::bfloat16);
    const auto* hc_pre_b = glm::hyper_prefill_status(
        w_b, hc_prefix, res_b, w_b.get(glm::layer_name(0) + ".input_layernorm.weight"));
    check(hc_pre_b != nullptr && hc_pre_b->collapse && hc_pre_b->expand,
          "eligible bf16 HC prefill enables after fp16 model A");

    glm::Hidden hidden_b{normal({2, 4, glm::hidden}, 202, 0.5f, mx::bfloat16)};
    const auto* hc_dec_b = glm::hc_decode_v2(
        w_b, hc_prefix, hidden_b, w_b.get(glm::layer_name(0) + ".input_layernorm.weight"), &sched);
    check(hc_dec_b != nullptr && hc_dec_b->enabled,
          "eligible bf16 HC decode enables after fp16 model A");

    glm::prepare_mla_weights(w_b, params_b.absorb_key[3], params_b.absorb_value[3], mla_prefix);
    check(glm::mla_hoist_status(w_b, mla_prefix, *params_b.absorb_key[3], *params_b.absorb_value[3]).enabled,
          "eligible bf16 MLA hoist enables after fp16 model A");
}

void test_dual_glm_order_parity() {
    // Standalone B
    const auto solo_b = run_glm_model(500);
    // Load and run A, then B
    const auto run_a = run_glm_model(700);
    (void)run_a;
    const auto after_a_b = run_glm_model(500);

    check(solo_b.kda_plan.enabled && after_a_b.kda_plan.enabled &&
              solo_b.kda_plan.scan == after_a_b.kda_plan.scan &&
              solo_b.kda_plan.value_rows == after_a_b.kda_plan.value_rows &&
              solo_b.kda_plan.split_prework == after_a_b.kda_plan.split_prework,
          "KDA prefill plan matches between A->B and standalone B");
    check(solo_b.hc_prefill_status.normalize == after_a_b.hc_prefill_status.normalize &&
              solo_b.hc_prefill_status.collapse == after_a_b.hc_prefill_status.collapse &&
              solo_b.hc_prefill_status.expand == after_a_b.hc_prefill_status.expand &&
              solo_b.hc_prefill_status.collapse_order == after_a_b.hc_prefill_status.collapse_order &&
              solo_b.hc_prefill_status.expand_mode == after_a_b.hc_prefill_status.expand_mode,
          "HC prefill status matches between A->B and standalone B");
    check(solo_b.hc_decode_status.enabled && after_a_b.hc_decode_status.enabled &&
              solo_b.hc_decode_status.collapse_order == after_a_b.hc_decode_status.collapse_order &&
              solo_b.hc_decode_status.expand_mode == after_a_b.hc_decode_status.expand_mode &&
              solo_b.hc_decode_status.expand_fused == after_a_b.hc_decode_status.expand_fused,
          "HC decode status matches between A->B and standalone B");
    check(solo_b.mla_hoist_status.enabled == after_a_b.mla_hoist_status.enabled,
          "MLA hoist status matches between A->B and standalone B");

    check(same(solo_b.kda_out, after_a_b.kda_out), "KDA output bitwise parity A->B vs solo B");
    check(same(solo_b.hc_prefill_out, after_a_b.hc_prefill_out), "HC prefill output bitwise parity A->B vs solo B");
    check(same(solo_b.hc_decode_out, after_a_b.hc_decode_out), "HC decode output bitwise parity A->B vs solo B");
    check(same(solo_b.mla_batch_out, after_a_b.mla_batch_out), "MLA batch output bitwise parity A->B vs solo B");
}

void test_20_round_safe_unload_barrier() {
    vf_device_purge_tls_caches();
    vf_device_sync_all_streams();
    vf_device_clear_cache();
    uint64_t base_active = 0, base_peak = 0, base_cache = 0;
    vf_mlx_memory(&base_active, &base_peak, &base_cache);
    check(base_active == 0 && base_cache == 0, "baseline memory before 20-round loop is zero");

    const auto aux_stream = vf::new_stream(mx::Device::gpu);
    for (int round = 0; round < 20; ++round) {
        {
            void* model_handle = nullptr;
            ok_status(vf_glm_model_new(64, 4, 0, &model_handle, error, sizeof error));
            auto* model = static_cast<vf::Model*>(model_handle);
            const auto scale = normal({3}, 8000 + round, 0.5f);
            const auto base = normal({24}, 8100 + round, 0.5f);
            const auto mixes = normal({4, 24}, 8200 + round, 0.5f, mx::float32);
            mx::eval(scale, base, mixes);
            model->weights.tensors.emplace("scale", scale);
            model->weights.tensors.emplace("base", base);

            void* session_handle = nullptr;
            ok_status(vf_text_session_new_bounded(model_handle, 64, &session_handle, error, sizeof error));
            auto* session = static_cast<vf::Session*>(session_handle);
            session->glm[0].conv = normal({3, glm::heads * glm::kda_dim * 3}, 8300 + round, 0.5f);
            session->glm[0].recurrent = normal({glm::heads, glm::kda_dim, glm::kda_dim}, 8400 + round, 0.05f, mx::float32);

            // Populate TLS caches, auxiliary stream work, and sampled readout mask_copy.
            glm::select_decode_qualified_cache()[0] = true;
            glm::prewarm_decode_done() = true;
            {
                mx::StreamContext aux_ctx(aux_stream);
                auto [pre, post, comb] = glm::mixing(mixes, glm::fp32_weight(scale), glm::fp32_weight(base));
                vf::async_eval(pre, post, comb);
            }
            vf::sampling::Params sp{};
            sp.temperature = 1.0f;
            sp.presence_penalty = 0.5f;
            const std::array<uint32_t, 64> mask_words{};
            const std::array<uint32_t, 64> seen_words{};
            vf_text_sampled_readout(
                &sp, mask_words.data(), mask_words.size(), seen_words.data(), seen_words.size());

            vf_text_session_free(session_handle);
            vf_text_model_free(model_handle);
        }
        // Steps 3-6 of unload barrier: purge TLS -> sync all streams -> clear cache -> sample.
        vf_device_purge_tls_caches();
        check(vf_device_sync_all_streams(), "sync all streams succeeds");
        check(vf_device_clear_cache(), "clear cache succeeds");

        uint64_t active = 0, peak = 0, cache = 0;
        vf_mlx_memory(&active, &peak, &cache);
        check(active == 0 && cache == 0,
              "round " + std::to_string(round) + " unload barrier returns active==0 and cache==0 (got active=" +
              std::to_string(active) + ", cache=" + std::to_string(cache) + ")");
        check(glm::fp32_weight_cache().empty(), "round fp32_weight TLS cache cleared");
        check(!glm::select_decode_qualified_cache()[0].has_value(),
              "round select_decode_qualified TLS cache cleared");
        check(!glm::prewarm_decode_done(), "round prewarm_decode_done TLS flag cleared");
        check(!vf::glm_kda_decode::last_status().probed &&
                  vf::glm_kda_decode::last_generation() == 0,
              "round glm_kda_decode TLS state cleared");
        check(vf::sampled_readout == nullptr && vf::sampled_readout_mask.capacity() == 0 &&
                  vf::sampled_readout_seen.capacity() == 0,
              "round sampled_readout mask/seen buffers cleared");
    }

    // Verify glm_kda_decode::probe_cache() isolates by generation and ~Model() erases its entries.
    {
        void* handle_a = nullptr;
        void* handle_b = nullptr;
        ok_status(vf_glm_model_new(64, 4, 0, &handle_a, error, sizeof error));
        ok_status(vf_glm_model_new(64, 4, 0, &handle_b, error, sizeof error));
        auto* model_a = static_cast<vf::Model*>(handle_a);
        auto* model_b = static_cast<vf::Model*>(handle_b);
        const auto zero = mx::zeros({1}, mx::float32);
        const vf::Quant q4{64, 4};
        const vf::glm_kda_decode::Projection proj{zero, zero, zero, q4};
        const std::array<vf::glm_kda_decode::Projection, 6> inputs{proj, proj, proj, proj, proj, proj};
        const vf::glm_kda_decode::Layer layer{zero, zero, zero, zero, proj, proj};
        auto p_a = vf::glm_kda_decode::probe_for(inputs, layer, model_a->weights.generation);
        auto p_b = vf::glm_kda_decode::probe_for(inputs, layer, model_b->weights.generation);
        check(p_a != p_b, "identical KDA decode quant signatures isolate by model generation");
        check(vf::glm_kda_decode::probe_cache().size() == 2,
              "both KDA decode generations present before unload");
        vf::glm_kda_decode::last_status().probed = true;
        vf::glm_kda_decode::last_generation() = model_b->weights.generation;
        vf_text_model_free(handle_a);
        check(vf::glm_kda_decode::probe_cache().size() == 1,
              "unloading model A erases only model A KDA decode probe entry");
        vf_text_model_free(handle_b);
        check(vf::glm_kda_decode::probe_cache().empty(),
              "unloading model B empties KDA decode probe cache");
        vf_device_purge_tls_caches();
        check(!vf::glm_kda_decode::last_status().probed &&
                  vf::glm_kda_decode::last_generation() == 0,
              "vf_device_purge_tls_caches resets KDA decode TLS state");
    }
}

}  // namespace

int main() {
    try {
        mx::set_default_device(mx::Device::gpu);
        const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
        test_ineligible_a_does_not_lock_out_b();
        vf_device_purge_tls_caches();
        vf_device_sync_all_streams();
        vf_device_clear_cache();
        test_dual_glm_order_parity();
        test_20_round_safe_unload_barrier();
    } catch (const std::exception& exc) {
        std::printf("FAIL exception: %s\n", exc.what());
        return 2;
    }
    std::printf("%s: %d failure(s)\n", failures ? "FAILED" : "OK", failures);
    return failures ? 1 : 0;
}
