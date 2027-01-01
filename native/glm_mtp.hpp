#pragma once

#include "stream_sync.hpp"
#include "metal_kernel.hpp"
#include "glm_batch.hpp"
#include "mlx/config.h"
#include "session_transaction.hpp"
#include "text_readout.hpp"

#include <mlx/backend/metal/kernels/steel/gemm/params.h>
#include <mlx/backend/metal/utils.h>

#include <atomic>
#include <mutex>
#include <span>

namespace vf::glm_mtp {

inline constexpr int layer = glm53::layers;
inline constexpr uint32_t no_draft = std::numeric_limits<uint32_t>::max();
inline constexpr int max_draft_k = 4;
inline constexpr int max_verify_rows = max_draft_k + 1;
inline const std::string prefix = glm53::layer_name(layer) + ".";
inline const std::string attention = prefix + "self_attn.";

struct Parameters {
    std::optional<Array> absorb_key, absorb_value;
};

struct Stats {
    uint64_t drafts = 0;
    uint64_t verify_steps = 0;
    uint64_t accepted = 0;
    uint64_t committed = 0;
    uint64_t folded_rows = 0;
    uint64_t draft_rows = 0;
    std::array<uint64_t, max_verify_rows + 1> verify_steps_by_rows{};
    std::array<uint64_t, max_draft_k> accepted_by_depth{};
};

struct State {
    explicit State(int context) : cache(context) {}

    glm53::Cache cache;
    std::optional<Array> pending;
    std::optional<uint32_t> drafted_input;
    std::array<uint32_t, max_draft_k> pending_drafts{};
    int pending_draft_count = 0;
    float ema_accept = 0.50f;
    Stats stats;
    bool valid = true;
};

inline void clear_pending_drafts(State& state) {
    state.pending_drafts.fill(0);
    state.pending_draft_count = 0;
}

inline void invalidate(State& state) {
    state.valid = false;
    state.pending.reset();
    state.drafted_input.reset();
    clear_pending_drafts(state);
}

// VESPERFORGE_GLM_MTP_K selects the NextN chain draft depth (1, 2, 3, 4 or auto).
inline int configured_k(const State& state) {
    const auto* value = std::getenv("VESPERFORGE_GLM_MTP_K");
    if (!value || value[0] == '\0') {
        return 1;
    }
    const std::string_view setting(value);
    if (setting == "1") return 1;
    if (setting == "2") return 2;
    if (setting == "3") return 3;
    if (setting == "4") return 4;
    if (setting == "auto") {
        if (state.ema_accept >= 0.50f) return 3;
        if (state.ema_accept >= 0.25f) return 2;
        return 1;
    }
    return 1;
}

inline uint32_t verify_row_count(const State& state, uint32_t draft1, uint32_t max_rows,
                                 int position, int context) {
    const int capped_max = std::min<int>(static_cast<int>(max_rows), max_verify_rows);
    int rows = 2;
    if (state.pending_draft_count > 0 && draft1 == state.pending_drafts[0]) {
        rows = std::min<int>(capped_max, 1 + state.pending_draft_count);
    }
    if (context > 0) {
        rows = std::min<int>(rows, std::max(2, context - position));
    }
    return static_cast<uint32_t>(std::max(2, rows));
}

struct NonFiniteLogits : std::runtime_error {
    NonFiniteLogits() : std::runtime_error("non-finite GLM NextN verification logits") {}
};

struct Mark {
    transaction::GlmMark cache;
    std::optional<Array> pending;
    std::optional<uint32_t> drafted_input;
    float ema_accept = 0.50f;
    Stats stats;
    bool valid;
};

inline Mark capture(const State& state) {
    return {transaction::capture(state.cache), state.pending, state.drafted_input,
            state.ema_accept, state.stats, state.valid};
}

inline void restore(State& state, const Mark& mark) {
    transaction::restore(state.cache, mark.cache);
    state.pending = mark.pending;
    state.drafted_input = mark.drafted_input;
    state.ema_accept = mark.ema_accept;
    state.stats = mark.stats;
    state.valid = mark.valid;
    clear_pending_drafts(state);
}

inline void prewarm_pair(Weights& w);

inline void (*&batch_prewarm_hook())(Weights&) {
    static void (*hook)(Weights&) = nullptr;
    return hook;
}

// GLM VLM stores NextN under the canonical prefix. Also accept the two NextN-only
// aliases oMLX recognizes, including their quant overrides and rotated banks.
inline void canonicalize(Weights& w) {
    const auto rename = [&](auto& entries, std::string_view alias) {
        std::vector<std::string> names;
        for (const auto& [name, value] : entries) {
            if (name.starts_with(alias)) {
                names.push_back(name);
            }
        }
        for (const auto& name : names) {
            auto node = entries.extract(name);
            node.key() = prefix + name.substr(alias.size());
            if (!entries.insert(std::move(node)).inserted) {
                throw std::runtime_error("duplicate GLM NextN tensor or quantization " + name);
            }
        }
    };
    for (const auto* alias : {"model.layers.45.", "language_model.model.layers.45."}) {
        rename(w.tensors, alias);
        rename(w.overrides, alias);
        rename(w.modes, alias);
        if (w.oqh) {
            rename(w.oqh->banks, alias);
        }
    }
}

inline void prepare(Weights& w, Parameters& params) {
    canonicalize(w);
    for (const auto* name : {"enorm.weight", "hnorm.weight", "input_layernorm.weight",
                             "post_attention_layernorm.weight", "shared_head.norm.weight"}) {
        if (w.get(prefix + name).shape() != mx::Shape{glm53::hidden}) {
            throw std::runtime_error(std::string("invalid GLM NextN norm ") + name);
        }
    }
    const auto& fused = w.get(prefix + "eh_proj.weight");
    const auto fusion = prefix + "eh_proj";
    const int features = w.has(fusion + ".scales")
        ? w.get(fusion + ".scales").shape(-1) * w.quant(fusion).group_size : fused.shape(-1);
    if (fused.ndim() != 2 || fused.shape(0) != glm53::hidden || features != 2 * glm53::hidden) {
        throw std::runtime_error("invalid GLM NextN eh_proj");
    }
    glm53::prepare_mla_weights(w, params.absorb_key, params.absorb_value, attention);
    glm53::stack_experts(w, layer);
    if (mx::default_device() == mx::Device::gpu) {
        if (!host_verify_readout()) {
            mx::eval(verify_readout(mx::zeros({2, glm53::vocabulary}, mx::bfloat16)));
        }
        prewarm_pair(w);
    }
}

inline Array norm(const Weights& w, const Array& x, const char* name) {
    return mx::fast::rms_norm(x, w.get(prefix + name + ".weight"), glm53::eps);
}

inline thread_local uint64_t fuse_kernel_calls = 0;
inline thread_local uint64_t fuse_lanes_calls = 0;

inline Array fuse_norms_stock(const Array& next_embedding, const Array& hidden,
                              const Array& enorm, const Array& hnorm,
                              mx::StreamOrDevice stream = {}) {
    return mx::concatenate(
        {mx::fast::rms_norm(next_embedding, enorm, glm53::eps, stream),
         mx::fast::rms_norm(hidden, hnorm, glm53::eps, stream)},
        1, stream);
}

inline constexpr auto fuse_norms_body = R"metal(
        float xe[4], xh[4];
        float acc_e = 0.0f, acc_h = 0.0f;
        for (int i = 0; i < 4; ++i) {
            xe[i] = float(er[i]);
            acc_e += xe[i] * xe[i];
            xh[i] = float(hr[i]);
            acc_h += xh[i] * xh[i];
        }
        acc_e = simd_sum(acc_e);
        acc_h = simd_sum(acc_h);
        if (sg == 0) {
            sums_e[lane] = 0.0f;
            sums_h[lane] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
            sums_e[sg] = acc_e;
            sums_h[sg] = acc_h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const float total_e = simd_sum(sums_e[lane]);
            const float total_h = simd_sum(sums_h[lane]);
            if (lane == 0) {
                inv_s[0] = metal::precise::rsqrt(total_e / D + eps[0]);
                inv_s[1] = metal::precise::rsqrt(total_h / D + eps[0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_e = inv_s[0];
        const float inv_h = inv_s[1];
        device T* out_e = out + size_t(row) * (2 * D) + lid * 4;
        device T* out_h = out_e + D;
        const device T* we = enorm + lid * 4;
        const device T* wh = hnorm + lid * 4;
        for (int i = 0; i < 4; ++i) {
            out_e[i] = we[i] * static_cast<T>(xe[i] * inv_e);
            out_h[i] = wh[i] * static_cast<T>(xh[i] * inv_h);
        }
        )metal";

inline Array fuse_norms_kernel(const Array& next_embedding, const Array& hidden,
                               const Array& enorm, const Array& hnorm,
                               mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm_mtp_fuse_norms", {"embed", "hidden", "enorm", "hnorm", "eps"}, {"out"},
        R"metal(
        constexpr uint D = 4096;
        const uint row = threadgroup_position_in_grid.x;
        const uint lid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        threadgroup float sums_e[32];
        threadgroup float sums_h[32];
        threadgroup float inv_s[2];

        const device T* er = embed + size_t(row) * D + lid * 4;
        const device T* hr = hidden + size_t(row) * D + lid * 4;
        )metal" + std::string(fuse_norms_body));
    const int rows = hidden.shape(0);
    auto e_c = mx::contiguous(next_embedding, false, stream);
    auto h_c = mx::contiguous(hidden, false, stream);
    auto we_c = mx::contiguous(enorm, false, stream);
    auto wh_c = mx::contiguous(hnorm, false, stream);
    auto eps_arr = mx::reshape(Array(glm53::eps), {1}, stream);
    return kernel({e_c, h_c, we_c, wh_c, eps_arr},
                  {{rows, 2 * glm53::hidden}}, {hidden.dtype()},
                  {1024 * rows, 1, 1}, {1024, 1, 1},
                  {{"T", hidden.dtype()}}, std::nullopt, false, stream)[0];
}

inline bool fuse_kernel_available() {
    if (!glm_kda_prefill::env_flag("VESPERFORGE_GLM_MTP_FUSE_KERNEL", true) ||
        mx::default_device() != mx::Device::gpu) {
        return false;
    }
    static std::atomic<bool> done{false};
    static bool passed = false;
    if (done.load(std::memory_order_acquire)) {
        return passed;
    }
    static std::mutex mutex;
    std::lock_guard lock(mutex);
    if (done.load(std::memory_order_relaxed)) {
        return passed;
    }
    try {
        const auto probe_stream = vf::new_stream(mx::Device::gpu);
        mx::StreamContext context(probe_stream);
        constexpr int rows = 16;
        auto keys = mx::random::split(mx::random::key(0x6d747066u), 4);
        auto k = [&](int i) { return mx::reshape(mx::slice(keys, {i, 0}, {i + 1, 2}), {2}); };
        auto bf16 = [&](const mx::Shape& shape, int idx, float scale) {
            return mx::astype(
                mx::random::normal(shape, mx::float32, 0.f, scale, k(idx), probe_stream),
                mx::bfloat16, probe_stream);
        };
        auto embed = bf16({rows, glm53::hidden}, 0, 1.0f);
        auto hidden = bf16({rows, glm53::hidden}, 1, 1.5f);
        auto enorm = bf16({glm53::hidden}, 2, 0.5f);
        auto hnorm = bf16({glm53::hidden}, 3, 0.5f);
        mx::eval(embed, hidden, enorm, hnorm);
        auto expected = fuse_norms_stock(embed, hidden, enorm, hnorm, probe_stream);
        auto actual = fuse_norms_kernel(embed, hidden, enorm, hnorm, probe_stream);
        passed = mx::array_equal(mx::view(actual, mx::uint16, probe_stream),
                                 mx::view(expected, mx::uint16, probe_stream),
                                 probe_stream)
                     .item<bool>();
    } catch (...) {
        passed = false;
    }
    done.store(true, std::memory_order_release);
    return passed;
}

inline Array fuse_norms(const Weights& w, const Array& hidden, const Array& next_embedding) {
    const auto& enorm = w.get(prefix + "enorm.weight");
    const auto& hnorm = w.get(prefix + "hnorm.weight");
    if (hidden.ndim() == 2 && next_embedding.ndim() == 2 &&
        hidden.shape() == next_embedding.shape() &&
        hidden.shape(0) >= 1 && hidden.shape(1) == glm53::hidden &&
        hidden.dtype() == mx::bfloat16 && next_embedding.dtype() == mx::bfloat16 &&
        enorm.dtype() == mx::bfloat16 && hnorm.dtype() == mx::bfloat16 &&
        enorm.shape() == mx::Shape{glm53::hidden} && hnorm.shape() == mx::Shape{glm53::hidden} &&
        fuse_kernel_available()) {
        ++fuse_kernel_calls;
        return fuse_norms_kernel(next_embedding, hidden, enorm, hnorm);
    }
    return fuse_norms_stock(next_embedding, hidden, enorm, hnorm);
}

inline Array fuse_norms_lanes_kernel(std::span<const Array> pending_rows,
                                     const Array& next_embedding,
                                     const Array& enorm, const Array& hnorm,
                                     mx::StreamOrDevice stream = {}) {
    static_assert(glm53::eps == 1e-5f);
    static const auto kernel = vf::metal_kernel(
        "vf_glm_mtp_fuse_norms_lanes",
        {"embed", "p0", "p1", "p2", "p3", "enorm", "hnorm"}, {"out"},
        R"metal(
        constexpr uint D = 4096;
        constexpr float EPS = 1e-5f;
        const uint row = threadgroup_position_in_grid.y;
        const uint lid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        threadgroup float sums_e[32];
        threadgroup float sums_h[32];
        threadgroup float inv_s[2];

        const device T* er = embed + size_t(row) * D + size_t(lid) * 4;
        const device T* hr = (row == 0 ? p0 : row == 1 ? p1 : row == 2 ? p2 : p3) +
                             size_t(lid) * 4;
        float xe[4], xh[4];
        float acc_e = 0.0f, acc_h = 0.0f;
        for (int i = 0; i < 4; ++i) {
            xe[i] = float(er[i]);
            acc_e += xe[i] * xe[i];
            xh[i] = float(hr[i]);
            acc_h += xh[i] * xh[i];
        }
        acc_e = simd_sum(acc_e);
        acc_h = simd_sum(acc_h);
        if (lane == 0) {
            sums_e[sg] = acc_e;
            sums_h[sg] = acc_h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const float total_e = simd_sum(sums_e[lane]);
            const float total_h = simd_sum(sums_h[lane]);
            if (lane == 0) {
                inv_s[0] = metal::precise::rsqrt(total_e / D + EPS);
                inv_s[1] = metal::precise::rsqrt(total_h / D + EPS);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_e = inv_s[0];
        const float inv_h = inv_s[1];
        device T* out_e = out + size_t(row) * (2 * D) + size_t(lid) * 4;
        device T* out_h = out_e + D;
        const device T* we = enorm + size_t(lid) * 4;
        const device T* wh = hnorm + size_t(lid) * 4;
        for (int i = 0; i < 4; ++i) {
            out_e[i] = we[i] * static_cast<T>(xe[i] * inv_e);
            out_h[i] = wh[i] * static_cast<T>(xh[i] * inv_h);
        }
        )metal");
    auto row_contig = [&](const Array& a) {
        return a.flags().row_contiguous ? a : mx::contiguous(a, false, stream);
    };
    const int count = static_cast<int>(pending_rows.size());
    std::vector<Array> inputs;
    inputs.reserve(7);
    inputs.push_back(row_contig(next_embedding));
    for (int i = 0; i < 4; ++i) {
        inputs.push_back(i < count ? row_contig(pending_rows[i]) : inputs[1]);
    }
    inputs.push_back(row_contig(enorm));
    inputs.push_back(row_contig(hnorm));
    return kernel(inputs, {{count, 2 * glm53::hidden}}, {next_embedding.dtype()},
                  {1024, count, 1}, {1024, 1, 1},
                  {{"T", next_embedding.dtype()}}, std::nullopt, false, stream)[0];
}

inline bool fuse_lanes_kernel_available() {
    // VESPERFORGE_GLM_MTP_FUSE_LANES=0 falls back to concatenating pending rows before fuse_norms.
    if (!glm_kda_prefill::env_flag("VESPERFORGE_GLM_MTP_FUSE_LANES", true) ||
        mx::default_device() != mx::Device::gpu) {
        return false;
    }
    static std::atomic<bool> done{false};
    static bool passed = false;
    if (done.load(std::memory_order_acquire)) {
        return passed;
    }
    static std::mutex mutex;
    std::lock_guard lock(mutex);
    if (done.load(std::memory_order_relaxed)) {
        return passed;
    }
    try {
        const auto probe_stream = vf::new_stream(mx::Device::gpu);
        mx::StreamContext context(probe_stream);
        auto keys = mx::random::split(mx::random::key(0x6d74706cu), 4);
        auto k = [&](int i) { return mx::reshape(mx::slice(keys, {i, 0}, {i + 1, 2}), {2}); };
        auto bf16 = [&](const mx::Shape& shape, int idx, float scale) {
            return mx::astype(
                mx::random::normal(shape, mx::float32, 0.f, scale, k(idx), probe_stream),
                mx::bfloat16, probe_stream);
        };
        auto embed_all = bf16({4, glm53::hidden}, 0, 1.0f);
        auto hidden_all = bf16({4, glm53::hidden}, 1, 1.5f);
        auto enorm = bf16({glm53::hidden}, 2, 0.5f);
        auto hnorm = bf16({glm53::hidden}, 3, 0.5f);
        mx::eval(embed_all, hidden_all, enorm, hnorm);
        bool ok = true;
        for (int count : {2, 3, 4}) {
            auto embed = glm53::row_slice(embed_all, 0, count);
            std::vector<Array> rows;
            rows.reserve(count);
            for (int i = 0; i < count; ++i) {
                rows.push_back(glm53::row_slice(hidden_all, i, i + 1));
            }
            auto expected = fuse_norms_stock(embed, mx::concatenate(rows, 0, probe_stream),
                                             enorm, hnorm, probe_stream);
            auto actual = fuse_norms_lanes_kernel(rows, embed, enorm, hnorm, probe_stream);
            if (!mx::array_equal(mx::view(actual, mx::uint16, probe_stream),
                                 mx::view(expected, mx::uint16, probe_stream),
                                 probe_stream).item<bool>()) {
                ok = false;
                break;
            }
        }
        passed = ok;
    } catch (...) {
        passed = false;
    }
    done.store(true, std::memory_order_release);
    return passed;
}

inline Array fuse_norms_lanes(const Weights& w, std::span<const Array> pending_rows,
                              const Array& next_embedding) {
    const auto& enorm = w.get(prefix + "enorm.weight");
    const auto& hnorm = w.get(prefix + "hnorm.weight");
    const int count = static_cast<int>(pending_rows.size());
    if (count >= 2 && count <= 4 &&
        next_embedding.ndim() == 2 && next_embedding.shape() == mx::Shape{count, glm53::hidden} &&
        next_embedding.dtype() == mx::bfloat16 &&
        enorm.dtype() == mx::bfloat16 && hnorm.dtype() == mx::bfloat16 &&
        enorm.shape() == mx::Shape{glm53::hidden} && hnorm.shape() == mx::Shape{glm53::hidden} &&
        std::all_of(pending_rows.begin(), pending_rows.end(), [](const Array& row) {
            return row.ndim() == 2 && row.shape() == mx::Shape{1, glm53::hidden} &&
                   row.dtype() == mx::bfloat16;
        }) &&
        fuse_lanes_kernel_available()) {
        ++fuse_lanes_calls;
        return fuse_norms_lanes_kernel(pending_rows, next_embedding, enorm, hnorm);
    }
    std::vector<Array> rows(pending_rows.begin(), pending_rows.end());
    return fuse_norms(w, mx::concatenate(std::move(rows), 0), next_embedding);
}

inline Array fuse(const Weights& w, const Array& hidden, const Array& next_embedding) {
    return w.linear(fuse_norms(w, hidden, next_embedding), prefix + "eh_proj");
}

inline void evaluate(glm53::Cache& cache, std::vector<Array> roots = {}) {
    glm53::retain_cache(cache, roots, nullptr);
    mx::eval(std::move(roots));
}

inline void async_evaluate(glm53::Cache& cache, std::vector<Array> roots = {}) {
    glm53::retain_cache(cache, roots, nullptr);
    vf::async_eval(std::move(roots));
}

inline void sync(State& state) {
    std::vector<Array> roots;
    if (state.pending) {
        roots.push_back(*state.pending);
    }
    evaluate(state.cache, std::move(roots));
}

struct Observation {
    Array latent;
    Array keys;
    Array gate;
};

inline Observation project_observation(const Weights& w, const Array& local) {
    const auto indexer = attention + "indexer";
    return {
        mx::fast::rms_norm(w.linear(local, attention + "kv_a_proj_with_mqa"),
                           w.get(attention + "kv_a_layernorm.weight"), glm53::eps),
        w.linear(local, indexer + ".wk"),
        mx::matmul(local, mx::transpose(w.get(indexer + ".index_kpool_compress_gate"))),
    };
}

// Execute the segment's split-K tree across the joined rows. MLX 0.32.5
// normally chooses the tree from the product's M, so stock matmul at the
// total row count can round differently from the products it replaces.
class ObserveSplitK : public mx::Primitive {
public:
    ObserveSplitK(mx::Stream stream, int bits, int splits)
        : Primitive(stream), bits_(bits), splits_(splits) {}

    void eval_cpu(const std::vector<Array>&, std::vector<Array>&) override {
        throw std::logic_error("GLM NextN split-K requires Metal");
    }

    void eval_gpu(const std::vector<Array>& inputs, std::vector<Array>& outputs) override {
        const auto& x = inputs[0];
        const auto& weight = inputs[1];
        auto& out = outputs[0];
        const int m = x.shape(0), n = weight.shape(0), k = x.shape(1);
        constexpr int tile = 64;
        const int tiles_m = (m + tile - 1) / tile;
        const int tiles_n = n / tile;
        const int partition_stride = m * n;
        const int partition_size = k / splits_;
        auto& device = mx::metal::device(stream().device);
        auto& encoder = mx::metal::get_command_encoder(stream());
        Array partials({splits_, m, n}, mx::float32, nullptr, {});
        partials.set_data(mx::allocator::malloc(partials.nbytes()));
        encoder.add_temporary(partials);
        out.set_data(mx::allocator::malloc(out.nbytes()));

        if (bits_) {
            const std::string name = "affine_qmm_t_nax_splitk_bfloat16_t_gs_64_b_" +
                std::to_string(bits_) + "_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1";
            encoder.set_compute_pipeline_state(device.get_kernel(name));
            encoder.set_input_array(weight, 0);
            encoder.set_input_array(inputs[2], 1);
            encoder.set_input_array(inputs[3], 2);
            encoder.set_input_array(x, 3);
            encoder.set_output_array(partials, 4);
            encoder.set_bytes(k, 5);
            encoder.set_bytes(n, 6);
            encoder.set_bytes(m, 7);
            encoder.set_bytes(partition_size, 8);
            encoder.set_bytes(partition_stride, 9);
            encoder.dispatch_threadgroups(MTL::Size(tiles_n, tiles_m, splits_), MTL::Size(128, 1, 1));
        } else {
            const bool aligned_m = m % tile == 0;
            const bool aligned_n = true;
            const mx::metal::MTLFCList constants{
                {&aligned_m, MTL::DataType::DataTypeBool, 200},
                {&aligned_n, MTL::DataType::DataTypeBool, 201},
            };
            const std::string name = "steel_gemm_splitk_nax_nt_" + mx::type_to_name(x) +
                "_float32_bm64_bn64_bk256_wm2_wn2";
            const auto hash = name + (aligned_m ? "_align_M_t" : "_align_M_f") + "_align_N_t_align_K_t";
            encoder.set_compute_pipeline_state(device.get_kernel(name, hash, constants));
            const mlx::steel::GEMMSpiltKParams params{
                m, n, k, k, k, n, tiles_n, tiles_m, splits_, partition_stride, partition_size,
                0, partition_size / 256,
            };
            encoder.set_input_array(x, 0);
            encoder.set_input_array(weight, 1);
            encoder.set_output_array(partials, 2);
            encoder.set_bytes(params, 3);
            encoder.dispatch_threadgroups(MTL::Size(tiles_n * tiles_m * splits_, 1, 1),
                                          MTL::Size(32, 2, 2));
        }

        const auto reduce = "steel_gemm_splitk_accum_" + mx::type_to_name(out) + "_float32";
        encoder.set_compute_pipeline_state(device.get_kernel(reduce));
        encoder.set_input_array(partials, 0);
        encoder.set_output_array(out, 1);
        encoder.set_bytes(splits_, 2);
        encoder.set_bytes(partition_stride, 3);
        encoder.set_bytes(n, 4);
        encoder.dispatch_threads(MTL::Size(n, m, 1), MTL::Size(64, 8, 1));
    }

    DEFINE_NAME(GlmObserveSplitK)
    std::vector<mx::Shape> output_shapes(const std::vector<Array>& inputs) override {
        return {{inputs[0].shape(0), inputs[1].shape(0)}};
    }
    bool is_equivalent(const Primitive& other) const override {
        const auto& rhs = static_cast<const ObserveSplitK&>(other);
        return bits_ == rhs.bits_ && splits_ == rhs.splits_;
    }

private:
    int bits_;
    int splits_;
};

inline Array joined_observe_projection(const Weights& w, const Array& x, const std::string& name,
                                       int n, bool dense_gate = false, int segment_tiles = 16) {
    const auto& weight = w.get(dense_gate ? name : name + ".weight");
    const bool quantized = !dense_gate && w.has(name + ".scales");
    int splits = 2;
    int bits = 0;
    std::vector<Array> inputs{mx::contiguous(x, false), mx::contiguous(weight, false)};
    if (quantized) {
        bits = w.quant(name).bits;
        const int tiles = n / 64 * segment_tiles;
        const int cores = glm_kda_prefill::gpu_core_count();
        const int max_tgs = cores > 0 ? std::min(256, 12 * cores) : 256;
        splits = 1;
        while (splits < 4 && tiles * splits * 2 <= max_tgs) {
            splits *= 2;
        }
        if (splits == 1) {
            return w.linear(x, name);
        }
        inputs.push_back(mx::contiguous(w.get(name + ".scales"), false));
        inputs.push_back(mx::contiguous(w.get(name + ".biases"), false));
    }
    const auto stream = mx::to_stream({});
    return Array({x.shape(0), n}, mx::bfloat16,
                 std::make_shared<ObserveSplitK>(stream, bits, splits), std::move(inputs));
}

inline void append_observation(const Weights& w, State& state, const Observation& rows) {
    state.cache.latent.append(rows.latent);
    glm53::append_pools(w, attention + "indexer", rows.keys, rows.gate, state.cache);
    state.stats.folded_rows += rows.latent.shape(0);
}

inline void prime(const Weights& w, State& state, const Array& hidden, const Array& next_embedding) {
    append_observation(w, state,
        project_observation(w, norm(w, fuse(w, hidden, next_embedding), "input_layernorm")));
}

// Multi-row exact priming for accepted draft prefixes in [1, 4], matching
// sequential singleton prime bit for bit.
inline void prime_exact_rows(const Weights& w, State& state, const Array& hidden,
                             const Array& next_embedding) {
    if (hidden.shape(0) <= 1) {
        prime(w, state, hidden, next_embedding);
        return;
    }
    const auto fused = fuse_norms(w, hidden, next_embedding);
    const auto projected = glm53::batch_linear(
        w, prefix + "eh_proj", fused, glm53::ProjectionFamily::dense);
    const auto local = norm(w, projected, "input_layernorm");
    const auto indexer = attention + "indexer";
    const auto latent = mx::fast::rms_norm(
        glm53::batch_linear(w, attention + "kv_a_proj_with_mqa", local, glm53::ProjectionFamily::mla),
        w.get(attention + "kv_a_layernorm.weight"), glm53::eps);
    const auto keys = glm53::batch_linear(
        w, indexer + ".wk", local, glm53::ProjectionFamily::mla);
    const auto gate = glm53::lane_matmul(
        local, mx::transpose(w.get(indexer + ".index_kpool_compress_gate")));
    append_observation(w, state, {latent, keys, gate});
}

// raw[i] pairs with embedding[i+1]. The first embedding finishes the preceding
// chunk's pending row (unless draft already appended it).
inline void observe(const Weights& w, State& state, const Array& raw, const Array& embedding,
                    uint32_t first_token) {
    if (!state.valid) {
        return;
    }
    const int rows = raw.shape(0);
    if (rows < 1 || raw.shape() != embedding.shape() || raw.shape() != mx::Shape{rows, glm53::hidden}) {
        throw std::invalid_argument("GLM NextN observation needs aligned trunk and embedding rows");
    }
    if (state.drafted_input && *state.drafted_input != first_token) {
        // The caller left the speculative timeline after drafting another input.
        invalidate(state);
        return;
    }
    const auto before = capture(state);
    try {
        const bool pair_pending = state.pending && !state.drafted_input;
        if (rows > 1) {
            auto hidden = glm53::row_slice(raw, 0, rows - 1);
            if (pair_pending) {
                prime(w, state, mx::concatenate({*state.pending, hidden}, 0), embedding);
            } else {
                prime(w, state, hidden, glm53::row_slice(embedding, 1, rows));
            }
        } else if (pair_pending) {
            prime(w, state, *state.pending, embedding);
        }
        auto pending = mx::gather(raw, Array(rows - 1), 0, {1, glm53::hidden});
        if (glm_kda_prefill::env_flag("VESPERFORGE_GLM_MTP_ASYNC_OBSERVE", true)) {
            async_evaluate(state.cache, {pending});
        } else {
            evaluate(state.cache, {pending});
        }
        state.pending = std::move(pending);
        state.drafted_input.reset();
        clear_pending_drafts(state);
    } catch (...) {
        restore(state, before);
        throw;
    }
}

struct ObserveView {
    State* state;
    Array raw;
    Array embedding;
    uint32_t first_token;
};

inline bool joined_observe_weight(const Weights& w, const std::string& name, int n, int k) {
    const auto& weight = w.get(name + ".weight");
    if (!w.has(name + ".scales")) {
        return weight.dtype() == mx::bfloat16 && weight.shape() == mx::Shape{n, k};
    }
    if (!w.affine(name)) return false;
    const auto [group, bits] = w.quant(name);
    const auto& scale = w.get(name + ".scales");
    const auto& bias = w.get(name + ".biases");
    return group == 64 && (bits == 4 || bits == 8) && weight.dtype() == mx::uint32 &&
        weight.shape() == mx::Shape{n, k * bits / 32} &&
        scale.dtype() == mx::bfloat16 && bias.dtype() == mx::bfloat16 &&
        scale.shape() == mx::Shape{n, k / group} && bias.shape() == scale.shape();
}

struct ObserveSegment {
    const ObserveView* view;
    std::optional<Array> pending;
    int first;
    int last;

    std::pair<Array, Array> pairs() const {
        const auto& raw = view->raw;
        const auto& embedding = view->embedding;
        const int rows = raw.shape(0);
        if (!pending) {
            return {glm53::row_slice(raw, 0, rows - 1), glm53::row_slice(embedding, 1, rows)};
        }
        return {rows == 1 ? *pending : mx::concatenate(
            {*pending, glm53::row_slice(raw, 0, rows - 1)}, 0), embedding};
    }
};

// Dispatch one threadgroup per paired row. Reading the input segments in
// place avoids copying both 4096-wide inputs before the rowwise norms.
inline Array fuse_norms_cohort(const Weights& w, std::span<const ObserveSegment> segments) {
    // VESPERFORGE_GLM_COHORT_NORMS_256=0 keeps the original launch for comparisons.
    const bool compact = glm_kda_prefill::env_flag("VESPERFORGE_GLM_COHORT_NORMS_256", true);
    const auto make_kernel = [](bool compact) {
        return vf::metal_kernel(
        compact ? "vf_glm_mtp_fuse_norms_cohort_256" : "vf_glm_mtp_fuse_norms_cohort",
        {"raw0", "embedding0", "pending0", "raw1", "embedding1", "pending1",
         "raw2", "embedding2", "pending2", "raw3", "embedding3", "pending3",
         "enorm", "hnorm", "eps", "bounds"}, {"out"},
        R"metal(
        constexpr uint D = 4096;
        const uint row = COMPACT ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x;
        const uint lid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        threadgroup float sums_e[32];
        threadgroup float sums_h[32];
        threadgroup float inv_s[2];

        const uint segment = row >= bounds[6] ? 3 :
                             row >= bounds[4] ? 2 : row >= bounds[2] ? 1 : 0;
        const uint i = row - bounds[2 * segment];
        const bool pair_pending = bounds[2 * segment + 1];
        const device T* raw = segment == 0 ? raw0 : segment == 1 ? raw1 :
                              segment == 2 ? raw2 : raw3;
        const device T* embedding = segment == 0 ? embedding0 : segment == 1 ? embedding1 :
                                    segment == 2 ? embedding2 : embedding3;
        const device T* pending = segment == 0 ? pending0 : segment == 1 ? pending1 :
                                  segment == 2 ? pending2 : pending3;
        const device T* er = embedding + size_t(i + !pair_pending) * D;
        const device T* hr = (pair_pending && i == 0 ? pending :
                              raw + size_t(i - pair_pending) * D);
        )metal" + (compact ? std::string(R"metal(
        float xe[4][4], xh[4][4];
        #pragma clang loop unroll(full)
        for (uint quad = 0; quad < 4; ++quad) {
            const uint col = (lid + quad * 256) * 4;
            float ae = 0.0f, ah = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                xe[quad][j] = float(er[col + j]);
                xh[quad][j] = float(hr[col + j]);
                ae += xe[quad][j] * xe[quad][j];
                ah += xh[quad][j] * xh[quad][j];
            }
            ae = simd_sum(ae);
            ah = simd_sum(ah);
            if (lane == 0) {
                sums_e[sg + quad * 8] = ae;
                sums_h[sg + quad * 8] = ah;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const float ae = simd_sum(sums_e[lane]);
            const float ah = simd_sum(sums_h[lane]);
            if (lane == 0) {
                inv_s[0] = metal::precise::rsqrt(ae / D + eps[0]);
                inv_s[1] = metal::precise::rsqrt(ah / D + eps[0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device T* dst = out + size_t(row) * (2 * D);
        #pragma clang loop unroll(full)
        for (uint quad = 0; quad < 4; ++quad) {
            const uint col = (lid + quad * 256) * 4;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                dst[col + j] = enorm[col + j] * static_cast<T>(xe[quad][j] * inv_s[0]);
                dst[D + col + j] = hnorm[col + j] * static_cast<T>(xh[quad][j] * inv_s[1]);
            }
        }
        )metal") : std::string(R"metal(
        er += lid * 4;
        hr += lid * 4;
        )metal") + fuse_norms_body));
    };
    static const auto old_kernel = make_kernel(false);
    static const auto compact_kernel = make_kernel(true);
    const auto& kernel = compact ? compact_kernel : old_kernel;

    auto row_contig = [](const Array& a) {
        return a.flags().row_contiguous ? a : mx::contiguous(a, false);
    };
    std::array<uint32_t, 8> bounds;
    bounds.fill(segments.back().last);
    std::vector<Array> inputs;
    inputs.reserve(16);
    for (size_t i = 0; i < 4; ++i) {
        if (i < segments.size()) {
            const auto& s = segments[i];
            inputs.push_back(row_contig(s.view->raw));
            inputs.push_back(row_contig(s.view->embedding));
            inputs.push_back(s.pending ? row_contig(*s.pending) : inputs[inputs.size() - 2]);
            bounds[i * 2] = s.first;
            bounds[i * 2 + 1] = s.pending.has_value();
        } else {
            inputs.push_back(inputs[0]);
            inputs.push_back(inputs[1]);
            inputs.push_back(inputs[2]);
        }
    }
    inputs.push_back(row_contig(w.get(prefix + "enorm.weight")));
    inputs.push_back(row_contig(w.get(prefix + "hnorm.weight")));
    inputs.push_back(mx::full({8}, glm53::eps, mx::float32));
    inputs.emplace_back(bounds.data(), mx::Shape{8}, mx::uint32);
    const int rows = segments.back().last;
    ++fuse_kernel_calls;
    return kernel(inputs, {{rows, 2 * glm53::hidden}}, {mx::bfloat16},
                  compact ? std::tuple{256, rows, 1} : std::tuple{1024 * rows, 1, 1},
                  {compact ? 256 : 1024, 1, 1}, {{"T", mx::bfloat16}, {"COMPACT", compact}},
                  std::nullopt, false, {})[0];
}

inline void observe_cohort(const Weights& w, std::span<const ObserveView> views) {
    // Validate every view before any state changes, then save handle-free marks.
    // A mark records append-only lengths as integers, so the latent and pool
    // buffers keep a single reference and slice_update still donates them in
    // place on long caches. Rollback lowers lengths and swaps tail handles.
    std::vector<std::pair<State*, Mark>> before;
    before.reserve(views.size());
    for (const auto& view : views) {
        if (!view.state || !view.state->valid) {
            continue;
        }
        const int rows = view.raw.ndim() == 2 ? view.raw.shape(0) : 0;
        if (rows < 1 || view.raw.shape() != view.embedding.shape() ||
            view.raw.shape() != mx::Shape{rows, glm53::hidden}) {
            throw std::invalid_argument("GLM NextN observation needs aligned trunk and embedding rows");
        }
        if (std::none_of(before.begin(), before.end(), [&](const auto& saved) {
                return saved.first == view.state;
            })) {
            before.emplace_back(view.state, capture(*view.state));
        }
    }
    std::vector<ObserveSegment> segments;
    segments.reserve(views.size());
    int offset = 0;
    try {
        for (const auto& view : views) {
            if (!view.state || !view.state->valid) {
                continue;
            }
            auto& state = *view.state;
            const int rows = view.raw.shape(0);
            if (state.drafted_input && *state.drafted_input != view.first_token) {
                invalidate(state);
                continue;
            }
            const auto prior = state.drafted_input ? std::nullopt : state.pending;
            const int pairs = rows - !prior;
            if (pairs > 0) {
                if (pairs > std::numeric_limits<int>::max() - offset) {
                    throw std::length_error("GLM NextN cohort rows overflow");
                }
                segments.push_back({&view, prior, offset, offset + pairs});
                offset += pairs;
            }
            state.pending = mx::gather(view.raw, Array(rows - 1), 0, {1, glm53::hidden});
            state.drafted_input.reset();
            clear_pending_drafts(state);
        }
        const auto indexer = attention + "indexer";
        const auto kv = attention + "kv_a_proj_with_mqa";
        const auto gate = indexer + ".index_kpool_compress_gate";
        constexpr std::array norms{"enorm.weight", "hnorm.weight", "input_layernorm.weight"};
        // VESPERFORGE_GLM_COHORT_GENERALIZE=0 restricts observe_cohort to the original 1024-row multi-segment path.
        const bool generalize = glm_kda_prefill::env_flag("VESPERFORGE_GLM_COHORT_GENERALIZE", true);
        const auto norms_ready = [&] {
            return fuse_kernel_available() &&
                std::all_of(norms.begin(), norms.end(), [&](const char* name) {
                    const auto& weight = w.get(prefix + name);
                    return weight.dtype() == mx::bfloat16 && weight.shape() == mx::Shape{glm53::hidden};
                });
        };
        const auto segment_bf16_ok = [](const ObserveSegment& segment) {
            return segment.view->raw.dtype() == mx::bfloat16 &&
                segment.view->embedding.dtype() == mx::bfloat16 &&
                (!segment.pending || (segment.pending->dtype() == mx::bfloat16 &&
                    segment.pending->shape() == mx::Shape{1, glm53::hidden}));
        };
        const int first_pairs = segments.empty() ? 0 : (segments.front().last - segments.front().first);
        const int seg_tiles = (first_pairs + 63) / 64;
        const bool pairs_eligible = generalize
            ? ((seg_tiles == 8 && (first_pairs == 511 || first_pairs == 512)) ||
               (seg_tiles == 16 && (first_pairs == 1023 || first_pairs == 1024)))
            : (first_pairs == 1023 || first_pairs == 1024);
        const bool batch = segments.size() > 1 && segments.size() <= 4 &&
            pairs_eligible &&
            std::string_view(mx::version()) == "0.32.5" &&
            mx::default_device() == mx::Device::gpu && mx::metal::is_nax_available() &&
            std::all_of(segments.begin(), segments.end(), [&](const auto& segment) {
                const int pairs = segment.last - segment.first;
                return ((pairs + 63) / 64 == seg_tiles) &&
                    ((seg_tiles == 8 && (pairs == 511 || pairs == 512)) ||
                     (seg_tiles == 16 && (pairs == 1023 || pairs == 1024))) &&
                    segment_bf16_ok(segment);
            }) &&
            norms_ready() &&
            joined_observe_weight(w, prefix + "eh_proj", glm53::hidden, 2 * glm53::hidden) &&
            joined_observe_weight(w, kv, glm53::rank, glm53::hidden) &&
            joined_observe_weight(w, indexer + ".wk", glm53::index_dim, glm53::hidden) &&
            w.get(gate).dtype() == mx::bfloat16 &&
            w.get(gate).shape() == mx::Shape{glm53::index_dim, glm53::hidden};
        if (batch) {
            const auto local = norm(w, w.linear(fuse_norms_cohort(w, segments), prefix + "eh_proj"),
                                    "input_layernorm");
            const auto latent = mx::fast::rms_norm(
                joined_observe_projection(w, local, kv, glm53::rank, false, seg_tiles),
                w.get(attention + "kv_a_layernorm.weight"), glm53::eps);
            const auto keys = joined_observe_projection(w, local, indexer + ".wk", glm53::index_dim, false, seg_tiles);
            const auto gates = joined_observe_projection(w, local, gate, glm53::index_dim, true, seg_tiles);
            std::vector<glm53::PoolSegment> pools;
            bool appended = false;
            if (glm53::cohort_pools_enabled()) {
                pools.reserve(segments.size());
                for (const auto& segment : segments) {
                    pools.push_back({&segment.view->state->cache, segment.first,
                                     segment.last - segment.first});
                }
                const auto keys_normed = mx::fast::layer_norm(
                    mx::contiguous(keys, false), w.get(indexer + ".k_norm.weight"), w.get(indexer + ".k_norm.bias"), 1e-6f);
                if (glm53::try_append_pools_cohort(keys_normed, mx::contiguous(gates, false),
                        w.get(indexer + ".index_kpool_compress_ape"), pools)) {
                    for (const auto& segment : segments) {
                        auto& state = *segment.view->state;
                        state.cache.latent.append(glm53::row_slice(latent, segment.first, segment.last));
                        state.stats.folded_rows += segment.last - segment.first;
                    }
                    appended = true;
                }
            }
            if (!appended) {
                for (const auto& segment : segments) {
                    const auto [first, last] = std::pair{segment.first, segment.last};
                    append_observation(w, *segment.view->state, {glm53::row_slice(latent, first, last),
                                                                 glm53::row_slice(keys, first, last),
                                                                 glm53::row_slice(gates, first, last)});
                }
            }
        } else {
            const bool inplace_pending = generalize &&
                mx::default_device() == mx::Device::gpu && norms_ready();
            for (const auto& s : segments) {
                const int pairs = s.last - s.first;
                if (inplace_pending && s.pending.has_value() && pairs >= 64 && segment_bf16_ok(s)) {
                    const std::array single{ObserveSegment{s.view, s.pending, 0, pairs}};
                    const auto local = norm(
                        w, w.linear(fuse_norms_cohort(w, single), prefix + "eh_proj"),
                        "input_layernorm");
                    append_observation(w, *s.view->state, project_observation(w, local));
                    continue;
                }
                const auto [hidden, embedding] = s.pairs();
                prime(w, *s.view->state, hidden, embedding);
            }
        }
        std::vector<Array> roots;
        for (const auto& entry : before) {
            auto* state = entry.first;
            if (state->pending) {
                roots.push_back(*state->pending);
                glm53::retain_cache(state->cache, roots, nullptr);
            }
        }
        if (!roots.empty()) {
            if (glm_kda_prefill::env_flag("VESPERFORGE_GLM_MTP_ASYNC_OBSERVE", true)) {
                vf::async_eval(std::move(roots));
            } else {
                mx::eval(std::move(roots));
            }
        }
    } catch (...) {
        for (const auto& [state, saved] : before) {
            restore(*state, saved);
        }
        throw;
    }
}

inline uint32_t draft(const Weights& w, Parameters& params, State& state, uint32_t token,
                      const Array& embedding, const glm_schedule::Decode& schedule) {
    if (!state.valid || !state.pending || state.drafted_input || token >= glm53::vocabulary ||
        embedding.shape() != mx::Shape{1, glm53::hidden}) {
        throw std::logic_error("GLM NextN draft needs one undrafted trunk row");
    }
    const auto before = capture(state);
    std::weak_ptr<Array::Data> latent_data, pools_data;
    if (const auto& storage = state.cache.latent.storage()) {
        latent_data = storage->data_shared_ptr();
    }
    if (const auto& storage = state.cache.pools.storage()) {
        pools_data = storage->data_shared_ptr();
    }
    const int pools_before = state.cache.pools.size();
    try {
        auto x = fuse(w, *state.pending, embedding);
        auto branch = norm(w, x, "input_layernorm");
        x = x + glm53::mla_with_weights(w, params.absorb_key, params.absorb_value,
            attention, branch, state.cache, true, 1, true);
        x = x + glm53::moe(w, prefix + "mlp", norm(w, x, "post_attention_layernorm"),
                          layer, false, state.cache.decode_moe, &schedule);
        auto pick = mx::argmax(w.linear(norm(w, x, "shared_head.norm"), "lm_head"), 1);
        // Wait if an async observe still holds a bank that this draft updates in place.
        // Check pools only when a new pool was appended, because sparse attention slices an unchanged pool bank.
        if (latent_data.use_count() > 1 ||
            (state.cache.pools.size() > pools_before && pools_data.use_count() > 1)) {
            mx::synchronize();
        }
        evaluate(state.cache, {pick});
        const auto result = pick.item<uint32_t>();
        state.drafted_input = token;
        state.pending_drafts.fill(0);
        state.pending_drafts[0] = result;
        state.pending_draft_count = 1;
        ++state.stats.drafts;
        ++state.stats.draft_rows;
        return result;
    } catch (...) {
        restore(state, before);
        throw;
    }
}

// Run K autoregressive NextN steps in a single GPU evaluation.
// Step 0 writes the ground-truth slot to state.cache and captures after_d1.
// Speculative steps 1..K-1 chain on device without intermediate evals and restore
// state.cache back to after_d1 before returning.
template <class Embed>
inline uint32_t draft_chain(const Weights& w, Parameters& params, State& state, uint32_t token,
                            const Array& embedding, const glm_schedule::Decode& schedule, int k,
                            std::span<const uint32_t> eos, [[maybe_unused]] Embed&& embed,
                            int context = 0, std::vector<Array> extra_roots = {}) {
    if (!state.valid || !state.pending || state.drafted_input || token >= glm53::vocabulary ||
        embedding.shape() != mx::Shape{1, glm53::hidden}) {
        throw std::logic_error("GLM NextN draft needs one undrafted trunk row");
    }
    const std::string embed_name = std::string(glm53::trunk) + "embed_tokens";
    const bool device_weight_embed =
        w.has(embed_name + ".weight") && !w.has_streamed_embedding(embed_name);
    int k_eff = std::clamp(k, 1, max_draft_k);
    if constexpr (!std::is_invocable_v<Embed&, const Array&>) {
        if (!device_weight_embed) {
            k_eff = 1;
        }
    }
    if (context > 0) {
        const int next_pos = state.cache.latent.size() + 1;
        const int max_useful = std::max(1, context - next_pos - 1);
        k_eff = std::min(k_eff, max_useful);
    }
    const auto before = capture(state);
    std::weak_ptr<Array::Data> latent_data, pools_data;
    if (const auto& storage = state.cache.latent.storage()) {
        latent_data = storage->data_shared_ptr();
    }
    if (const auto& storage = state.cache.pools.storage()) {
        pools_data = storage->data_shared_ptr();
    }
    const int pools_before = state.cache.pools.size();
    try {
        auto x = fuse(w, *state.pending, embedding);
        auto branch = norm(w, x, "input_layernorm");
        x = x + glm53::mla_with_weights(w, params.absorb_key, params.absorb_value,
            attention, branch, state.cache, true, 1, true);
        x = x + glm53::moe(w, prefix + "mlp", norm(w, x, "post_attention_layernorm"),
                          layer, false, state.cache.decode_moe, &schedule);
        std::vector<Array> picks;
        picks.reserve(static_cast<size_t>(k_eff));
        picks.push_back(mx::argmax(w.linear(norm(w, x, "shared_head.norm"), "lm_head"), 1));
        const auto after_d1 = transaction::capture(state.cache);

        for (int j = 1; j < k_eff; ++j) {
            Array next_emb = [&]() -> Array {
                if constexpr (std::is_invocable_v<Embed&, const Array&>) {
                    return embed(picks.back());
                } else {
                    return w.embedding(picks.back(), embed_name);
                }
            }();
            x = fuse(w, x, next_emb);
            auto step_branch = norm(w, x, "input_layernorm");
            x = x + glm53::mla_with_weights(w, params.absorb_key, params.absorb_value,
                attention, step_branch, state.cache, true, 1, true);
            x = x + glm53::moe(w, prefix + "mlp", norm(w, x, "post_attention_layernorm"),
                              layer, false, state.cache.decode_moe, &schedule);
            picks.push_back(mx::argmax(w.linear(norm(w, x, "shared_head.norm"), "lm_head"), 1));
        }

        Array picks_concat = (k_eff == 1) ? picks[0] : mx::concatenate(picks, 0);
        if (latent_data.use_count() > 1 ||
            (state.cache.pools.size() > pools_before && pools_data.use_count() > 1)) {
            mx::synchronize();
        }
        std::vector<Array> roots = std::move(extra_roots);
        roots.push_back(picks_concat);
        if (after_d1.keys_tail) {
            roots.push_back(*after_d1.keys_tail);
        }
        if (after_d1.gate_tail) {
            roots.push_back(*after_d1.gate_tail);
        }
        evaluate(state.cache, std::move(roots));

        const auto* picked = picks_concat.data<uint32_t>();
        state.pending_drafts.fill(0);
        state.pending_draft_count = 0;
        for (int j = 0; j < k_eff; ++j) {
            const uint32_t tok = picked[j];
            state.pending_drafts[static_cast<size_t>(j)] = tok;
            ++state.pending_draft_count;
            if (std::find(eos.begin(), eos.end(), tok) != eos.end()) {
                break;
            }
        }
        if (k_eff >= 2) {
            transaction::restore(state.cache, after_d1);
        }
        state.drafted_input = token;
        ++state.stats.drafts;
        state.stats.draft_rows += static_cast<uint64_t>(k_eff);
        return state.pending_drafts[0];
    } catch (...) {
        restore(state, before);
        throw;
    }
}

namespace detail {

inline Array hc_mix_rows(const Array& residual, const Array& weight, float eps) {
    return glm_hc_mix::project_rows(residual, weight, eps, residual.shape(0) <= 4);
}

inline const glm_hc_decode::Status* batch_hc_v2_status(
    const Weights& w, const std::string& hc_prefix, const glm53::Hidden& carry,
    const Array& norm_weight, const glm_schedule::Decode& decode) {
    const auto& residual = carry.pending ? carry.pending->residual : carry.x;
    const int rows = residual.ndim() == 3 ? residual.shape(0) : 0;
    if (rows <= 4) {
        return glm53::hc_decode_v2(w, hc_prefix, carry, norm_weight, &decode);
    }
    if (!decode.fused_hc() || decode.verify_g6() ||
        mx::default_device() != mx::Device::gpu || glm_decode_profile::hc_v2_widths() == 0) {
        return nullptr;
    }
    const auto& fn = w.get(hc_prefix + "fn");
    const auto& scale = w.get(hc_prefix + "scale");
    const auto& base = w.get(hc_prefix + "base");
    if (!glm_hc_mix::supports_residual(residual) || !glm_hc_mix::supports_weight(fn) ||
        scale.size() != 3 || base.size() != glm_hc_decode::mixes ||
        norm_weight.dtype() != residual.dtype() ||
        norm_weight.shape() != mx::Shape{glm53::hidden}) {
        return nullptr;
    }
    const glm_hc_decode::Weights4 weights{
        fn, glm53::fp32_weight(scale), glm53::fp32_weight(base), norm_weight};
    const uint64_t gen = precision::current().model_generation
        ? precision::current().model_generation
        : w.generation;
    const auto& on = glm_hc_decode::status(
        weights, glm53::eps,
        [&](const Array& row) {
            glm_schedule::Decode stock(32, 1);
            --glm_schedule::counts.decode_steps;
            return glm53::prepare_hyper(w, hc_prefix, row, norm_weight, &stock);
        },
        [&](const glm53::HyperInput& input, const Array& out) {
            glm_schedule::Decode stock(32, 1);
            --glm_schedule::counts.decode_steps;
            return glm53::finish_hyper(input, out, norm_weight, &stock);
        },
        gen);
    return on.enabled ? &on : nullptr;
}

template<class Branch>
inline void batch_hc_site(const Weights& w, const std::string& hc_prefix, glm53::Hidden& carry,
                          const Array& norm_weight, const glm_schedule::Decode& schedule,
                          Branch&& branch) {
    const auto& residual = carry.pending ? carry.pending->residual : carry.x;
    const int rows = residual.shape(0);
    if (rows <= 4) {
        if (glm53::hc_decode_v2(w, hc_prefix, carry, norm_weight, &schedule)) {
            glm53::hyper_decode(w, hc_prefix, carry, norm_weight, &schedule, branch);
        } else {
            carry.x = glm53::batch_hyper(w, hc_prefix, carry.value(), norm_weight, schedule, branch);
        }
        return;
    }
    if (const auto* on = batch_hc_v2_status(w, hc_prefix, carry, norm_weight, schedule)) {
        const auto& fn = w.get(hc_prefix + "fn");
        const auto scale = glm53::fp32_weight(w.get(hc_prefix + "scale"));
        const auto base = glm53::fp32_weight(w.get(hc_prefix + "base"));
        std::optional<Array> scores;
        std::optional<Array> h;
        if (carry.pending) {
            Array next = carry.pending->residual;
            scores = glm_hc_decode::fold_mix(
                *carry.pending, fn, glm53::eps, on->expand_mode, on->expand_fused,
                glm_hc_decode::default_columns, &next);
            h = std::move(next);
            ++glm_hc_decode::counts.deferred;
            glm_hc_mix::calls += rows;
        } else {
            h = mx::contiguous(carry.x);
            scores = hc_mix_rows(*h, fn, glm53::eps);
        }
        auto collapsed = glm_hc_prefill::collapse(
            *scores, *h, scale, base, norm_weight, glm53::eps, on->collapse_order);
        --glm_hc_prefill::counts.collapse;
        ++glm_hc_decode::counts.sites;
        glm_hc_decode::counts.rows += rows;
        auto out = branch(collapsed.branch);
        if (out.dtype() != h->dtype() || out.shape() != mx::Shape{rows, glm53::hidden}) {
            throw std::logic_error("GLM batch MTP branch returned an unexpected shape");
        }
        carry.pending = glm_hc_decode::Pending{
            std::move(out), std::move(*h), std::move(collapsed.post), std::move(collapsed.comb)};
        carry.status = on;
        return;
    }
    carry.x = glm53::batch_hyper(w, hc_prefix, carry.value(), norm_weight, schedule, branch);
}

inline std::optional<glm_router::Selection> batch_router_rows(
    const Weights& w, const std::string& name, const Array& x, int layer_idx, int profile_width) {
    if (!glm_router::enabled(profile_width)) {
        return std::nullopt;
    }
    const auto& weight = w.get(name + ".gate.weight");
    const auto& bias = w.get(name + ".gate.e_score_correction_bias");
    const int rows = x.shape(0);
    if (x.ndim() != 2 || rows < 1 || rows > 8 || x.shape(1) != glm_router::hidden ||
        weight.shape() != mx::Shape{glm_router::experts, glm_router::hidden} ||
        bias.shape() != mx::Shape{glm_router::experts} ||
        x.dtype() != mx::bfloat16 || !glm_router::supports_weight_dtype(weight.dtype()) ||
        !glm_router::supports_weight_dtype(bias.dtype()) ||
        mx::default_device() != mx::Device::gpu || !glm_decode_profile::exact_fp32()) {
        return std::nullopt;
    }
    const bool witness = glm_router::verify_enabled();
    auto scores = glm_router::score(x, weight, bias, witness);
    auto selected = glm_router::select(scores[0], scores[1]);
    if (rows <= 4) {
        auto& row = glm_router::counters[rows];
        ++row[glm_router::calls];
        row[glm_router::layer_mask] |= uint64_t{1} << layer_idx;
        if (witness) {
            const auto diffs = glm_router::compare(x, weight, bias, scores, selected);
            ++row[glm_router::checks];
            for (size_t i = 0; i < diffs.size(); ++i) {
                row[glm_router::raw_diff + i] += diffs[i];
            }
        }
    }
    return selected;
}

inline Array batch_moe_rows(const Weights& w, const std::string& name, const Array& x,
                            glm_decode_moe::State& plan_state,
                            std::span<glm_decode_moe::State* const> fallback_states,
                            int layer_idx, const glm_schedule::Decode& decode) {
    using namespace glm53;
    const int rows = x.shape(0);
    const int profile_width = (rows >= 2 && rows <= 4) ? rows : 4;
    const bool batched = mx::default_device() == mx::Device::gpu &&
        glm_decode_moe::batched_enabled(profile_width) &&
        decode.fused_moe() && x.dtype() == mx::bfloat16;
    const glm_decode_moe::Plan* bound = nullptr;
    if (batched) {
        if (const auto& plan = plan_state.plans.get(precision::current().effective(),
                                                    [&] { return glm_decode_moe::make_plan(w, name); })) {
            bound = &*plan;
        }
    }
    const bool fuse_shared = bound && bound->fuses_shared(
        !w.has_fast_mlp(name + ".shared_experts") &&
        (rows >= 2 && rows <= 4 && glm_decode_moe::batch_shared_enabled(rows)));
    std::optional<Array> shared;
    if (!fuse_shared) {
        shared = batch_shared_expert(w, name, x);
    }
    auto separate = [&](const Array& routed) {
        if (!shared) {
            shared = batch_shared_expert(w, name, x);
        }
        return routed + *shared;
    };

    const glm_decode_moe::V2Status* v2 =
        bound ? moe_decode_v2(w, name, *bound, profile_width, decode) : nullptr;

    auto selection = batch_router_rows(w, name, x, layer_idx, profile_width);
    const auto ensure_selection = [&] {
        if (!selection) {
            const auto& gate = w.get(name + ".gate.weight");
            const auto& bias = w.get(name + ".gate.e_score_correction_bias");
            const auto inputs = mx::split(x, rows, 0);
            std::vector<Array> ids, weights;
            ids.reserve(rows);
            weights.reserve(rows);
            for (const auto& row : inputs) {
                auto selected = glm_router::stock(row, gate, bias).selected;
                ids.push_back(std::move(selected.ids));
                weights.push_back(std::move(selected.weights));
            }
            selection.emplace(glm_router::Selection{
                mx::concatenate(std::move(ids), 0), mx::concatenate(std::move(weights), 0)});
        }
    };

    if (!bound && decode.fused_moe() && !decode.verify_moe() &&
        (rows >= 2 && rows <= 8) && glm_decode_moe::union_input(x)) {
        if (const auto plan = glm_decode_moe::make_union_plan(w, name)) {
            if (const auto launch = plan->launch(rows, true)) {
                ensure_selection();
                if (glm_decode_moe::union_routes(x, selection->ids, selection->weights)) {
                    return separate(glm_decode_moe::union_routed_moe(
                        *plan, x, selection->ids, selection->weights, *launch));
                }
            }
        }
    }

    auto singleton = [&] {
        return map_rows(x, [&](int r, const Array& row) {
            std::optional<glm_router::Selection> selected;
            if (selection) {
                selected.emplace(glm_router::Selection{
                    row_slice(selection->ids, r, r + 1),
                    row_slice(selection->weights, r, r + 1)});
            }
            auto& st = r < static_cast<int>(fallback_states.size()) ? *fallback_states[r] : plan_state;
            return moe(w, name, row, layer_idx, false, st, &decode, true, std::move(selected));
        });
    };

    if (v2) {
        ensure_selection();
        auto active = glm_decode_moe::activate_rows(
            *bound, x, &selection->ids, fuse_shared);
        auto result = glm_decode_moe::combine_rows(
            *bound, active.out, selection->ids, selection->weights, fuse_shared, v2->down_rows);
        if (rows <= 4) {
            ++glm_decode_moe::v2_counts.layers[rows];
            ++glm_decode_moe::counts.batched_layers[rows];
            if (fuse_shared) {
                ++glm_decode_moe::counts.shared_layers[rows];
            }
        }
        return fuse_shared ? result : separate(result);
    }

    if (!bound) {
        return separate(singleton());
    }
    ensure_selection();
    auto activated = glm_decode_moe::activate(*bound, x, selection->ids, fuse_shared);
    auto result = glm_decode_moe::combine(*bound, activated, selection->ids,
                                          selection->weights, fuse_shared);
    if (rows <= 4) {
        ++glm_decode_moe::counts.batched_layers[rows];
        if (fuse_shared) {
            ++glm_decode_moe::counts.shared_layers[rows];
        }
    }
    if (decode.verify_moe()) {
        const auto routed = singleton();
        const auto reference = fuse_shared ? separate(routed) : routed;
        if (!glm_g6::same_bits(result, reference)) {
            throw std::runtime_error("GLM batched MTP experts differ from the separate expert path");
        }
        if (rows <= 4) {
            ++glm_decode_moe::counts.batched_verified[rows];
            if (fuse_shared) {
                ++glm_decode_moe::counts.shared_verified[rows];
            }
        }
    }
    return fuse_shared ? result : separate(result);
}

}  // namespace detail

using TrunkMark = std::array<transaction::GlmMark, glm53::layers>;

struct KdaChainLayer {
    bool active = false;
    std::optional<Array> tail;
    std::optional<Array> state1;
    std::optional<Array> factors;
};

struct TrunkRollback {
    int rows = 0;
    std::array<TrunkMark, max_verify_rows - 1> marks{};
    std::array<KdaChainLayer, glm53::layers> kda_chain{};
};

struct TrunkRows {
    Array raw;
    Array scores;
};

inline void commit_trunk(std::span<glm53::Cache> cache, const TrunkRollback& rollback,
                         int committed, std::vector<Array>& eval_roots) {
    namespace kda = glm_kda_decode;
    for (int i = 0; i < glm53::layers; ++i) {
        if (rollback.kda_chain[i].active) {
            const auto& ch = rollback.kda_chain[i];
            cache[i].conv = mx::slice(*ch.tail, {committed - 1, 0},
                                      {committed + 2, kda::channels});
            cache[i].recurrent = kda::materialize_chain_state(
                *ch.state1, *ch.factors, committed);
            eval_roots.push_back(*cache[i].conv);
            if (committed >= 2) {
                eval_roots.push_back(*cache[i].recurrent);
            }
        } else if (committed < rollback.rows) {
            transaction::restore(cache[i], rollback.marks[static_cast<size_t>(committed - 1)][i]);
            if (cache[i].keys_tail) {
                eval_roots.push_back(*cache[i].keys_tail);
            }
            if (cache[i].gate_tail) {
                eval_roots.push_back(*cache[i].gate_tail);
            }
        }
    }
}

// Use the same qualified projections and gate arithmetic as singleton KDA.
// The chain kernel stores S1 and compact rank-1 factors so commit_trunk
// materializes only the final committed state.
inline std::optional<Array> advance_chain_kda(Weights& w, glm53::Parameters& params, int layer_idx,
                                              const std::string& p, const Array& x,
                                              glm53::Cache& cache, TrunkRollback& rollback,
                                              const glm_schedule::Decode& schedule) {
    namespace kda = glm_kda_decode;
    const int rows = x.shape(0);
    if (!schedule.fused_kda() || schedule.verify_g6() ||
        mx::default_device() != mx::Device::gpu || x.dtype() != mx::bfloat16 ||
        glm_decode_profile::kda_v2_widths() == 0 || x.shape(1) != glm53::hidden ||
        rows < 2 || rows > max_verify_rows || !cache.conv || !cache.recurrent) {
        return std::nullopt;
    }
    const kda::Lane lane{*cache.conv, *cache.recurrent};
    if (!kda::lane_supported(lane, x.dtype())) {
        return std::nullopt;
    }
    const auto bound = glm53::bind_kda_decode(w, params, layer_idx, p);
    if (!bound) {
        return std::nullopt;
    }
    const auto projected = kda::project(x, bound->inputs);
    const auto& desc = bound->layer;
    const auto mode = bound->fb_mode;
    if (kda::chain_ready(bound->inputs, desc, mode)) {
        auto out = kda::step_chain_rows(projected, lane, desc, mode, rows);
        auto& ch = rollback.kda_chain[layer_idx];
        ch.active = true;
        ch.tail = std::move(out.tail);
        ch.state1 = std::move(out.state1);
        ch.factors = std::move(out.factors);
        glm_g6::counts[glm_g6::kda_calls] += rows;
        return std::move(out.mixed);
    }
    auto out = kda::step_sequential(projected, lane, desc, mode);
    for (int r = 0; r < rows - 1; ++r) {
        auto& mark = rollback.marks[static_cast<size_t>(r)][layer_idx];
        mark = transaction::capture(cache);
        mark.conv = std::move(out.conv[static_cast<size_t>(r)]);
        mark.recurrent = std::move(out.state[static_cast<size_t>(r)]);
    }
    cache.conv = std::move(out.conv[static_cast<size_t>(rows - 1)]);
    cache.recurrent = std::move(out.state[static_cast<size_t>(rows - 1)]);
    glm_g6::counts[glm_g6::kda_calls] += rows;
    return std::move(out.mixed);
}

// Bind only projections with a common affine layout. Every output must
// match the same row-exact projection used by batch_linear.
inline std::array<std::optional<Array>, 4> mla_pair_projections(
    const Weights& w, const Array& x, std::span<const std::string> names) {
    std::array<std::optional<Array>, 4> outputs;
    const int k = x.shape(-1);
    if (!glm_proj::multi_enabled() ||
        !glm_decode_profile::exact_fp32() || !glm_proj::input_ok(x, k)) {
        return outputs;
    }
    std::array<std::optional<glm_proj::Projection>, 4> bound;
    for (size_t i = 0; i < names.size(); ++i) {
        bound[i] = glm_proj::bind(w, names[i], k);
    }
    for (size_t i = 0; i < names.size(); ++i) {
        if (!bound[i]) {
            continue;
        }
        std::vector<glm_proj::Projection> projections;
        std::array<size_t, 4> indices;
        for (size_t j = i; j < names.size(); ++j) {
            if (bound[j] && bound[j]->quant.bits == bound[i]->quant.bits &&
                bound[j]->quant.group_size == bound[i]->quant.group_size) {
                indices[projections.size()] = j;
                projections.push_back(*bound[j]);
            }
        }
        for (size_t j = 0; j < projections.size(); ++j) {
            bound[indices[j]].reset();
        }
        if (projections.size() < 2) {
            continue;
        }
        if (glm_proj::multi_ready(projections, k, x.shape(0), [&](const Array& probe, int j) {
                return glm53::batch_linear(w, names[indices[j]], probe, glm53::ProjectionFamily::mla);
            })) {
            auto values = glm_proj::multi_qmv(x, projections, static_cast<int>(projections.size()));
            for (size_t j = 0; j < values.size(); ++j) {
                outputs[indices[j]] = std::move(values[j]);
            }
        }
    }
    return outputs;
}

inline void prewarm_observe_and_readout(const Weights& w) {
    if (mx::default_device() != mx::Device::gpu) return;
    struct Restore {
        uint64_t calls = fuse_kernel_calls;
        uint64_t lanes = fuse_lanes_calls;
        ~Restore() {
            fuse_kernel_calls = calls;
            fuse_lanes_calls = lanes;
        }
    } restore;
    using namespace glm53;
    if (w.has(prefix + "enorm.weight") && w.has(prefix + "hnorm.weight") &&
        w.get(prefix + "enorm.weight").dtype() == mx::bfloat16 &&
        w.get(prefix + "hnorm.weight").dtype() == mx::bfloat16 && fuse_kernel_available()) {
        const auto x = glm_proj::random_rows({2, hidden}, 0x6d747045u);
        const ObserveView view{nullptr, x, x, 0};
        const std::array segments{ObserveSegment{&view, std::nullopt, 0, 1}};
        mx::eval(fuse_norms_cohort(w, segments));
        const auto p0 = row_slice(x, 0, 1);
        const auto p1 = row_slice(x, 1, 2);
        const std::array pending{p0, p1};
        mx::eval(fuse_norms_lanes(w, pending, x));
    }
    prewarm_cohort_pools();
    const std::string name = std::string(trunk) + "norm.weight";
    if (w.has(name)) {
        const auto& weight = w.get(name);
        for (int width = 2; width <= 4; ++width) {
            mx::eval(batch_readout(glm_proj::random_rows({width, streams, hidden},
                                                        0x6d747046u + width), weight));
        }
    }
}

inline void prewarm_pair(Weights& w) {
    using namespace glm53;
    const auto saved_schedule = glm_schedule::counts;
    const auto saved_hc = glm_hc_decode::counts;
    const auto saved_mix = glm_hc_mix::calls;
    const auto saved_hc_widths = glm_hc_mix::dispatches_by_width;
    const auto saved_batch = batch_counts;
    const auto saved_rows = row_exact_qmv::calls;
    const auto saved_reg = row_exact_qmv::register_tile_calls;
    const auto saved_select = fast_select_counts;
    const auto saved_sdpa = glm_mla_decode_sdpa::counts;
    const auto saved_proj = glm_proj::counts;
    const auto saved_dense = dense_stock_m4_projection_calls;
    const auto saved_kda = glm_kda_decode::counts;
    const auto saved_hoisted = mla_hoisted_layers;
    const auto saved_absorb = absorb_bf16_rows_counts;
    const auto saved_router = glm_router::counters;
    const auto saved_moe = glm_decode_moe::counts;
    const auto saved_moe_v2 = glm_decode_moe::v2_counts;
    const auto saved_hc_prefill = glm_hc_prefill::counts;
    try {
        // Run the bitwise probes with the same FP32 Metal configuration as
        // exact decode. They publish their result once per process or thread.
        const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
        // Prewarm rows=1 and rows=2 sparse pool selectors (both BF16 and FP32 banks) and
        // rows=2 sparse MLA decode SDPA so the first draft or verify_mtp2 step at >= 2048
        // tokens pays no synchronous qualification probe or Metal JIT stall.
        if (mx::default_device() == mx::Device::gpu) {
            prewarm_observe_and_readout(w);
            constexpr int prewarm_pools = pool_budget + 2;
            constexpr int prewarm_past = pool_budget * pool_width;
            constexpr int prewarm_context = prewarm_pools * pool_width;
            const auto idx_q = glm_proj::random_rows({5, index_heads, index_dim}, 0x6d747033u);
            const auto idx_w = glm_proj::random_rows({5, index_heads}, 0x6d747034u);
            const auto bank = mx::random::normal(
                {prewarm_pools, index_dim}, mx::float32, 0.f, 1.f, mx::random::key(0x6d747035u));
            const auto bank16 = mx::astype(bank, mx::bfloat16);
            mx::eval(idx_q, idx_w, bank, bank16);
            std::vector<Array> sparse_outputs;
            Array ids2 = select_decode(
                mx::slice(idx_q, {0, 0, 0}, {2, index_heads, index_dim}),
                mx::slice(idx_w, {0, 0}, {2, index_heads}), bank16, prewarm_past, 2, prewarm_context);
            sparse_outputs.push_back(ids2);
            sparse_outputs.push_back(select_decode(
                mx::slice(idx_q, {0, 0, 0}, {2, index_heads, index_dim}),
                mx::slice(idx_w, {0, 0}, {2, index_heads}), bank, prewarm_past, 2, prewarm_context));
            for (int r : {1, 3, 4, 5}) {
                auto rq = mx::slice(idx_q, {0, 0, 0}, {r, index_heads, index_dim});
                auto rw = mx::slice(idx_w, {0, 0}, {r, index_heads});
                sparse_outputs.push_back(select_decode(rq, rw, bank16, prewarm_past, r, prewarm_context));
                sparse_outputs.push_back(select_decode(rq, rw, bank, prewarm_past, r, prewarm_context));
            }
            const auto query = glm_proj::random_rows({2, heads, rank}, 0x6d747036u);
            const auto latent = glm_proj::random_rows({prewarm_context, rank}, 0x6d747037u);
            sparse_outputs.push_back(glm_mla_decode_sdpa::run(query, latent, ids2));
            mx::eval(std::move(sparse_outputs));
        }
        // Materialize only scratch activations and decode bindings. Session
        // caches are built by prefill, with their actual admitted context.
        const glm_schedule::Decode schedule(32 | 64, 1);
        const auto x = glm_proj::random_rows({2, hidden}, 0x6d747031u);
        const auto p0 = layer_name(0);
        const auto hc = p0 + ".hc_attn_";
        if (w.has(p0 + ".input_layernorm.weight")) {
            Hidden carry{mx::broadcast_to(mx::expand_dims(x, 1), {2, streams, hidden})};
            const auto& norm = w.get(p0 + ".input_layernorm.weight");
            if (hc_decode_v2(w, hc, carry, norm, &schedule)) {
                const auto identity = [](const Array& branch) { return branch; };
                hyper_decode(w, hc, carry, norm, &schedule, identity);
                hyper_decode(w, hc, carry, norm, &schedule, identity);
                mx::eval(carry.value());
            }
        }
        glm53::Parameters scratch;
        scratch.generation = w.generation;
        for (int i = 0; i < layers; ++i) {
            const auto p = layer_name(i) + ".self_attn.";
            if (!sparse(i)) {
                if (const auto bound = bind_kda_decode(w, scratch, i, p)) {
                    glm_kda_decode::pair_ready(bound->inputs, bound->layer, bound->fb_mode, w.generation);
                    glm_kda_decode::chain_ready(bound->inputs, bound->layer, bound->fb_mode, w.generation);
                }
                continue;
            }
            const auto indexer = p + "indexer";
            if (!w.has(p + "q_a_proj.weight") || !w.has(p + "q_a_layernorm.weight")) {
                continue;
            }
            const std::array input_names{p + "q_a_proj", p + "kv_a_proj_with_mqa",
                                         indexer + ".wk", indexer + ".weights_proj"};
            const std::array query_names{p + "q_b_proj", indexer + ".wq_b"};
            const auto& norm = w.get(p + "q_a_layernorm.weight");
            const auto normalized = glm_proj::random_rows({2, norm.shape(0)}, 0x6d747032u);
            mla_pair_projections(w, x, input_names);
            mla_pair_projections(w, normalized, query_names);
            if (i == 3 && !packed_kv_b(w, p) && (w.has(p + "kv_b_proj.weight") || split_mla_heads(w, p))) {
                std::optional<Array> key, value;
                prepare_mla_weights(w, key, value, p);
                const auto& status = mla_hoist_status(w, p, *key, *value);
                if (status.absorb_bf16_rows) {
                    const auto q2 = glm_proj::random_rows({2, heads, q_dim}, 0x6d74703bu);
                    const auto v2 = glm_proj::random_rows({2, heads, rank}, 0x6d74703cu);
                    mx::eval(q2, v2);
                    std::vector<Array> out;
                    if (auto ok = mla_absorb_bf16_rows(q2, *key, false)) out.push_back(std::move(*ok));
                    if (auto ov = mla_absorb_bf16_rows(v2, *value, true)) out.push_back(std::move(*ov));
                    if (!out.empty()) mx::eval(std::move(out));
                }
            }
        }
        if (auto* hook = batch_prewarm_hook()) {
            hook(w);
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "vesperforge: GLM NextN pair prewarm skipped: %s\n", error.what());
    }
    glm_schedule::counts = saved_schedule;
    glm_hc_decode::counts = saved_hc;
    glm_hc_mix::calls = saved_mix;
    glm_hc_mix::dispatches_by_width = saved_hc_widths;
    batch_counts = saved_batch;
    row_exact_qmv::calls = saved_rows;
    row_exact_qmv::register_tile_calls = saved_reg;
    fast_select_counts = saved_select;
    glm_mla_decode_sdpa::counts = saved_sdpa;
    glm_proj::counts = saved_proj;
    dense_stock_m4_projection_calls = saved_dense;
    glm_kda_decode::counts = saved_kda;
    mla_hoisted_layers = saved_hoisted;
    absorb_bf16_rows_counts = saved_absorb;
    glm_router::counters = saved_router;
    glm_decode_moe::counts = saved_moe;
    glm_decode_moe::v2_counts = saved_moe_v2;
    glm_hc_prefill::counts = saved_hc_prefill;
}

inline TrunkRows trunk_rows(Weights& w, glm53::Parameters& params, std::span<glm53::Cache> cache,
                            const Array& embedded, glm_schedule::Decode& schedule,
                            TrunkRollback& rollback) {
    using namespace glm53;
    const int rows = embedded.shape(0);
    if (rows < 2 || rows > max_verify_rows) {
        throw std::invalid_argument("GLM NextN trunk_rows requires 2 to 5 rows");
    }
    rollback = TrunkRollback{};
    rollback.rows = rows;
    Hidden hidden_state{mx::broadcast_to(mx::expand_dims(embedded, 1), {rows, streams, hidden})};
    auto& roots = schedule.roots();
    roots.reserve(layers * 6 + 1);
    for (int i = 0; i < layers; ++i) {
        const auto name = layer_name(i);
        const auto p = name + ".self_attn.";
        auto& state = cache[i];
        detail::batch_hc_site(w, name + ".hc_attn_", hidden_state,
            w.get(name + ".input_layernorm.weight"), schedule,
            [&](const Array& input) {
                const auto linear = [&](const Array& a, const std::string& proj) {
                    return batch_linear(w, proj, a,
                        sparse(i) ? ProjectionFamily::mla : ProjectionFamily::kda);
                };
                if (!sparse(i)) {
                    if (auto out = advance_chain_kda(w, params, i, p, input, state, rollback, schedule)) {
                        return linear(*out, p + "o_proj");
                    }
                    const auto flat = project_kda(p, input, linear);
                    const auto advance = [&](int row) {
                        const KdaInput step{row_slice(flat.combined, row, row + 1),
                            row_slice(flat.forget, row, row + 1), row_slice(flat.beta, row, row + 1),
                            row_slice(flat.gate, row, row + 1)};
                        return advance_kda(w, params, i, p, step, input.dtype(), state, &schedule);
                    };
                    std::vector<Array> parts;
                    parts.reserve(static_cast<size_t>(rows));
                    for (int r = 0; r < rows; ++r) {
                        parts.push_back(advance(r));
                        if (r + 1 < rows) {
                            rollback.marks[static_cast<size_t>(r)][i] = transaction::capture(state);
                        }
                    }
                    return linear(mx::concatenate(std::move(parts), 0), p + "o_proj");
                }

                const auto indexer = p + "indexer";
                const auto packed = packed_kv_b(w, p);
                auto& key = params.absorb_key[i];
                auto& value = params.absorb_value[i];
                if (!packed) {
                    prepare_mla_weights(w, key, value, p);
                }
                const MlaHoistStatus hoist_status = !packed
                    ? mla_hoist_status(w, p, *key, *value)
                    : MlaHoistStatus{};
                const bool hoist = !packed && glm_decode_profile::exact_fp32() && hoist_status.enabled;
                const bool absorb_rows = hoist && hoist_status.absorb_bf16_rows;
                const auto norm_rows = [&](const Array& x, const Array& weight) {
                    const auto norm = [&](const Array& row) { return mx::fast::rms_norm(row, weight, eps); };
                    return hoist ? norm(x) : map_rows(x, [&](int, const Array& row) { return norm(row); });
                };
                const int past = state.latent.size();
                const bool sparse_step = past + rows > 2048;
                const std::array input_names{p + "q_a_proj", p + "kv_a_proj_with_mqa",
                                             indexer + ".wk", indexer + ".weights_proj"};
                const auto projected = mla_pair_projections(
                    w, input, std::span(input_names).first(sparse_step ? 4 : 3));
                const auto projection = [&](size_t idx) {
                    return projected[idx] ? *projected[idx] : linear(input, input_names[idx]);
                };
                const auto q_norm = norm_rows(projection(0), w.get(p + "q_a_layernorm.weight"));
                const std::array query_names{p + "q_b_proj", indexer + ".wq_b"};
                const auto views = sparse_step ? mla_pair_projections(w, q_norm, query_names)
                                               : std::array<std::optional<Array>, 4>{};
                const auto query = [&](size_t idx) {
                    return views[idx] ? *views[idx] : linear(q_norm, query_names[idx]);
                };
                auto q = query(0);
                auto kv_rows = norm_rows(projection(1), w.get(p + "kv_a_layernorm.weight"));
                auto raw_keys = projection(2);
                const auto gate_weight = mx::transpose(w.get(indexer + ".index_kpool_compress_gate"));
                auto gate_rows = hoist ? lane_matmul(input, gate_weight)
                    : map_rows(input, [&](int, const Array& row) { return mx::matmul(row, gate_weight); });

                // Single in-place append of all latent rows and at most one pool append,
                // then construct intermediate rollback marks from pure slices and lengths.
                state.latent.append(kv_rows);
                auto latent_all = state.latent.active();
                const int old_pools_len = state.pools.size();
                const int old_tail_len = state.keys_tail ? state.keys_tail->shape(0) : 0;
                auto normed_keys = mx::fast::layer_norm(
                    raw_keys, w.get(indexer + ".k_norm.weight"),
                    w.get(indexer + ".k_norm.bias"), 1e-6f);
                Array all_keys = state.keys_tail
                    ? mx::concatenate({*state.keys_tail, normed_keys}, 0)
                    : normed_keys;
                Array all_gate = state.gate_tail
                    ? mx::concatenate({*state.gate_tail, gate_rows}, 0)
                    : gate_rows;
                const int total_n = old_tail_len + rows;
                const int complete = (total_n / pool_width) * pool_width;
                if (complete > 0) {
                    auto k_comp = (complete == total_n) ? all_keys : row_slice(all_keys, 0, complete);
                    auto g_comp = (complete == total_n) ? all_gate : row_slice(all_gate, 0, complete);
                    state.pools.append(compress_pools_4(
                        k_comp, g_comp, w.get(indexer + ".index_kpool_compress_ape")));
                }
                if (total_n > complete) {
                    state.keys_tail = row_slice(all_keys, complete, total_n);
                    state.gate_tail = row_slice(all_gate, complete, total_n);
                } else {
                    state.keys_tail.reset();
                    state.gate_tail.reset();
                }
                const bool pools_present = state.pools.storage().has_value();
                for (int r = 0; r < rows - 1; ++r) {
                    const int committed_c = r + 1;
                    const int n_c = old_tail_len + committed_c;
                    const int pools_c = old_pools_len + (n_c / pool_width);
                    const int rem_start = (n_c / pool_width) * pool_width;
                    auto& mark = rollback.marks[static_cast<size_t>(r)][i];
                    mark = transaction::GlmMark{};
                    mark.latent = {past + committed_c, true};
                    mark.pools = {pools_c, pools_present && pools_c > 0};
                    if (n_c > rem_start) {
                        mark.keys_tail = row_slice(all_keys, rem_start, n_c);
                        mark.gate_tail = row_slice(all_gate, rem_start, n_c);
                    }
                }

                // Preserve singleton head contractions and their accumulation order.
                const auto project = [&](const Array& in_rows, bool unembed) -> Array {
                    if (absorb_rows) {
                        if (auto fast = mla_absorb_bf16_rows(in_rows, unembed ? *value : *key, unembed)) {
                            return std::move(*fast);
                        }
                    }
                    const int width_dim = unembed ? rank : q_dim;
                    auto parts = mx::split(in_rows, rows, 0);
                    std::vector<Array> out_parts;
                    out_parts.reserve(static_cast<size_t>(rows));
                    for (int r = 0; r < rows; ++r) {
                        auto part = mx::reshape(parts[static_cast<size_t>(r)], {heads, 1, width_dim});
                        auto out_r = mla_head_projection(packed, key, value, part, unembed);
                        out_parts.push_back(mx::transpose(out_r, {1, 0, 2}));
                    }
                    return mx::concatenate(std::move(out_parts), 0);
                };
                auto queries = project(mx::reshape(q, {rows, heads, q_dim}), false);
                const auto query_row = [&](int row) {
                    return mx::slice(queries, {row, 0, 0}, {row + 1, heads, rank});
                };
                const auto dense_row = [&](int row) {
                    const int end = past + row + 1;
                    auto emb = mx::expand_dims(query_row(row), 2);
                    auto kv = mx::reshape(row_slice(latent_all, 0, end), {1, 1, end, rank});
                    return mx::squeeze(mx::fast::scaled_dot_product_attention(
                        emb, kv, kv, 0.0625f, -1, ""), 2);
                };

                auto attended = [&] {
                    if (past + rows <= 2048) {
                        std::vector<Array> parts;
                        parts.reserve(static_cast<size_t>(rows));
                        for (int r = 0; r < rows; ++r) {
                            parts.push_back(dense_row(r));
                        }
                        return mx::concatenate(std::move(parts), 0);
                    }
                    auto index_q = mx::reshape(query(1), {rows, index_heads, index_dim});
                    auto idx_w = mla_index_weights(projection(3));
                    if (past >= 2048) {
                        return attend_sparse(queries, latent_all, index_q, idx_w, state.pools, past,
                                             schedule.defer_sparse(), 1, true);
                    }
                    const int dense_count = 2048 - past;
                    std::vector<Array> parts;
                    parts.reserve(static_cast<size_t>(dense_count) + 1);
                    for (int r = 0; r < dense_count; ++r) {
                        parts.push_back(dense_row(r));
                    }
                    auto sparse_q = mx::slice(queries, {dense_count, 0, 0}, {rows, heads, rank});
                    auto sparse_iq = mx::slice(index_q, {dense_count, 0, 0}, {rows, index_heads, index_dim});
                    auto sparse_iw = row_slice(idx_w, dense_count, rows);
                    parts.push_back(attend_sparse(sparse_q, latent_all, sparse_iq, sparse_iw,
                                                  state.pools, past + dense_count,
                                                  schedule.defer_sparse(), 1, true));
                    return mx::concatenate(std::move(parts), 0);
                }();
                auto values = mx::reshape(project(attended, true), {rows, heads * q_dim});
                return linear(values, p + "o_proj");
            });
        detail::batch_hc_site(w, name + ".hc_ffn_", hidden_state,
            w.get(name + ".post_attention_layernorm.weight"), schedule,
            [&](const Array& input) {
                if (i < 3) {
                    const auto linear = [&](const Array& a, const char* proj) {
                        return batch_linear(w, name + ".mlp." + proj, a, ProjectionFamily::dense);
                    };
                    return linear(swiglu(linear(input, "gate_proj"), linear(input, "up_proj")),
                                  "down_proj");
                }
                return detail::batch_moe_rows(w, name + ".mlp", input, cache[i].decode_moe,
                                              {}, i, schedule);
            });

        schedule.start_layer(i, layers);
        if (rollback.kda_chain[i].active) {
            roots.push_back(*rollback.kda_chain[i].tail);
            schedule.remember(glm_schedule::Root::conv);
            roots.push_back(*rollback.kda_chain[i].state1);
            schedule.remember(glm_schedule::Root::recurrent);
            roots.push_back(*rollback.kda_chain[i].factors);
            schedule.remember(glm_schedule::Root::recurrent);
        } else {
            retain_cache(state, roots, &schedule);
        }
        if (schedule.grouped()) {
            schedule.submit(i + 1, layers, hidden_state.handle());
        } else {
            roots.push_back(hidden_state.handle());
            mx::eval(roots);
            schedule.check_cache(roots, 0, roots.size() - 1);
            roots.clear();
        }
    }
    std::optional<Array> raw_opt;
    auto normed = batch_readout(hidden_state.value(),
                                w.get(std::string(trunk) + "norm.weight"), &raw_opt);
    return {std::move(*raw_opt), batch_linear(w, "lm_head", normed, ProjectionFamily::head)};
}

inline TrunkRows trunk_pair(Weights& w, glm53::Parameters& params, std::span<glm53::Cache> cache,
                            const Array& embedded, glm_schedule::Decode& schedule,
                            TrunkMark& first) {
    TrunkRollback rollback;
    auto out = trunk_rows(w, params, cache, embedded, schedule, rollback);
    namespace kda = glm_kda_decode;
    for (int i = 0; i < glm53::layers; ++i) {
        if (rollback.kda_chain[i].active) {
            const auto& ch = rollback.kda_chain[i];
            first[i] = transaction::capture(cache[i]);
            first[i].conv = mx::slice(*ch.tail, {0, 0}, {3, kda::channels});
            first[i].recurrent = *ch.state1;
            cache[i].conv = mx::slice(*ch.tail, {1, 0}, {4, kda::channels});
            cache[i].recurrent = kda::materialize_chain_state(*ch.state1, *ch.factors, 2);
        } else {
            first[i] = rollback.marks[0][i];
        }
    }
    return out;
}

struct Step {
    std::array<uint32_t, max_verify_rows> tokens{};
    uint32_t count = 0;
    uint32_t next_draft = no_draft;
};

// Verify tok0 plus up to K in [1, 4] chained drafts in one trunk forward pass,
// roll back rejected trunk rows at 0 bits, and draft the next chain.
// Pass draft_k_override > 0 to pin the follow-up draft depth (used by verify_mtp2).
template<class Embed>
Step verify_mtp_k(Weights& w, glm53::Parameters& trunk, Parameters& params,
                  std::span<glm53::Cache> cache, State& state,
                  uint32_t tok0, uint32_t draft1, int position, int context,
                  uint32_t max_rows, std::span<const uint32_t> eos,
                  glm_schedule::Decode& schedule, Embed&& embed,
                  std::span<float> logits = {}, int draft_k_override = 0) {
    using namespace glm53;
    if (cache.size() != layers || !state.valid || !state.pending ||
        state.drafted_input != tok0 || state.cache.latent.size() != position ||
        position < 1 || max_rows < 2 || (context > 0 && position >= context - 1) ||
        tok0 >= vocabulary || draft1 >= vocabulary ||
        mx::default_device() != mx::Device::gpu) {
        throw std::invalid_argument("invalid GLM NextN verification frontier");
    }
    if (std::any_of(trunk.experts_ready.begin() + 3, trunk.experts_ready.end(),
                    [](bool ready) { return !ready; })) {
        throw std::logic_error("GLM NextN verification requires a prefilled trunk");
    }
    for (int i = 0; i < layers; ++i) {
        if (sparse(i) && (cache[i].latent.size() != position ||
                          cache[i].pools.size() != position / pool_width)) {
            throw std::logic_error("GLM NextN and trunk MLA positions disagree");
        }
    }

    const int rows_count = static_cast<int>(verify_row_count(state, draft1, max_rows, position, context));
    if (!logits.empty() && logits.size() != static_cast<size_t>(rows_count) * vocabulary) {
        throw std::invalid_argument("invalid GLM NextN verification logits buffer size");
    }
    std::array<uint32_t, max_verify_rows> ids{};
    ids[0] = tok0;
    ids[1] = draft1;
    for (int r = 2; r < rows_count; ++r) {
        const uint32_t tok = state.pending_drafts[static_cast<size_t>(r - 1)];
        if (tok >= vocabulary) {
            throw std::invalid_argument("invalid GLM NextN chained draft token");
        }
        ids[static_cast<size_t>(r)] = tok;
    }

    auto input = embed(std::span<const uint32_t>(ids.data(), static_cast<size_t>(rows_count)));
    if (input.shape() != mx::Shape{rows_count, hidden} || input.dtype() != mx::bfloat16) {
        throw std::runtime_error("GLM NextN verification requires BF16 embedding rows");
    }
    const bool verify_donation =
        glm_mla_decode_sdpa::env_switch("VESPERFORGE_GLM_MTP_VERIFY_DONATION", false);
    struct BankProbe {
        const void* latent_ptr = nullptr;
        int latent_cap = 0;
        const void* pools_ptr = nullptr;
        int pools_cap = 0;
        mx::Dtype pools_dtype = mx::bfloat16;
    };
    std::array<BankProbe, layers> probes{};
    TrunkMark before;
    TrunkRollback rollback;
    for (int i = 0; i < layers; ++i) {
        before[i] = transaction::capture(cache[i]);
        if (verify_donation && sparse(i)) {
            if (const auto& lb = cache[i].latent.storage()) {
                probes[i].latent_ptr = lb->buffer().raw_ptr();
                probes[i].latent_cap = lb->shape(0);
            }
            if (const auto& pb = cache[i].pools.storage()) {
                probes[i].pools_ptr = pb->buffer().raw_ptr();
                probes[i].pools_cap = pb->shape(0);
                probes[i].pools_dtype = pb->dtype();
            }
        }
    }
    const auto head_before = capture(state);
    try {
        auto rows = trunk_rows(w, trunk, cache, input, schedule, rollback);
        if (rows.scores.shape() != mx::Shape{rows_count, vocabulary}) {
            throw std::runtime_error("invalid GLM NextN verification logits shape");
        }
        const bool use_device_readout = logits.empty() && !host_verify_readout();
        std::optional<Array> host_scores;
        Array readout = use_device_readout
            ? verify_readout(rows.scores)
            : [&] {
                  host_scores = fp32(rows.scores);
                  return *host_scores;
              }();
        if (schedule.grouped()) {
            schedule.readout(readout, rows.raw);
        } else {
            mx::eval(readout, rows.raw);
        }
        if (verify_donation) {
            for (int i = 0; i < layers; ++i) {
                if (!sparse(i)) {
                    continue;
                }
                const auto& lb = cache[i].latent.storage();
                if (probes[i].latent_ptr && probes[i].latent_cap >= position + rows_count &&
                    (!lb || lb->buffer().raw_ptr() != probes[i].latent_ptr)) {
                    throw std::runtime_error("GLM NextN verify copied a fixed-capacity MLA latent bank");
                }
                const auto& pb = cache[i].pools.storage();
                if (probes[i].pools_ptr && pb && pb->dtype() == probes[i].pools_dtype &&
                    probes[i].pools_cap >= cache[i].pools.size() &&
                    pb->buffer().raw_ptr() != probes[i].pools_ptr) {
                    throw std::runtime_error("GLM NextN verify copied a fixed-capacity MLA pool bank at layer " + std::to_string(i) + " pos " + std::to_string(position) + " size " + std::to_string(cache[i].pools.size()) + " cap " + std::to_string(probes[i].pools_cap));
                }
            }
        }
        std::array<uint32_t, max_verify_rows> picks{};
        if (use_device_readout) {
            const auto* words = readout.data<uint32_t>();
            for (int r = 0; r < rows_count; ++r) {
                if (!words[2 * r]) {
                    throw NonFiniteLogits();
                }
                picks[static_cast<size_t>(r)] = words[2 * r + 1];
            }
        } else {
            const auto* values = host_scores->data<float>();
            if (!std::all_of(values, values + static_cast<size_t>(rows_count) * vocabulary,
                             [](float v) { return std::isfinite(v); })) {
                throw NonFiniteLogits();
            }
            for (int r = 0; r < rows_count; ++r) {
                const auto* start = values + static_cast<size_t>(r) * vocabulary;
                picks[static_cast<size_t>(r)] = static_cast<uint32_t>(
                    std::max_element(start, start + vocabulary) - start);
            }
        }
        const auto terminal = [&](uint32_t token) {
            return std::find(eos.begin(), eos.end(), token) != eos.end();
        };
        int accepted = 0;
        while (accepted < rows_count - 1 &&
               picks[static_cast<size_t>(accepted)] == ids[static_cast<size_t>(accepted + 1)] &&
               !terminal(picks[static_cast<size_t>(accepted)])) {
            ++accepted;
        }
        const int committed = accepted + 1;
        const uint32_t current = picks[static_cast<size_t>(committed - 1)];
        const bool draft_next =
            !terminal(current) && (context <= 0 || position + committed < context);

        std::vector<Array> trunk_roots;
        commit_trunk(cache, rollback, committed, trunk_roots);

        if (accepted >= 1) {
            prime_exact_rows(w, state, row_slice(rows.raw, 0, accepted),
                             row_slice(input, 1, accepted + 1));
        }

        const float step_rate =
            static_cast<float>(accepted) / static_cast<float>(rows_count - 1);
        state.ema_accept = 0.8f * state.ema_accept + 0.2f * step_rate;
        state.pending = glm53::row_slice(rows.raw, committed - 1, committed);
        state.drafted_input.reset();
        clear_pending_drafts(state);

        uint32_t proposal = no_draft;
        if (draft_next) {
            const int k_next = draft_k_override > 0 ? draft_k_override : configured_k(state);
            proposal = draft_chain(
                w, params, state, current,
                embed(std::span<const uint32_t>(&current, 1)),
                schedule, k_next, eos, embed, context, std::move(trunk_roots));
        } else {
            if (accepted >= 1) {
                evaluate(state.cache, std::move(trunk_roots));
            } else if (!trunk_roots.empty()) {
                mx::eval(std::move(trunk_roots));
            }
        }
        ++state.stats.verify_steps;
        state.stats.accepted += static_cast<uint64_t>(accepted);
        state.stats.committed += static_cast<uint64_t>(committed);
        if (rows_count >= 0 && rows_count <= max_verify_rows) {
            ++state.stats.verify_steps_by_rows[static_cast<size_t>(rows_count)];
        }
        for (int j = 0; j < accepted && j < max_draft_k; ++j) {
            ++state.stats.accepted_by_depth[static_cast<size_t>(j)];
        }
        if (!logits.empty() && host_scores) {
            std::copy_n(host_scores->data<float>(), logits.size(), logits.data());
        }
        Step result{};
        for (int r = 0; r < committed; ++r) {
            result.tokens[static_cast<size_t>(r)] = picks[static_cast<size_t>(r)];
        }
        result.count = static_cast<uint32_t>(committed);
        result.next_draft = proposal;
        return result;
    } catch (...) {
        schedule.roots().clear();
        for (int i = 0; i < layers; ++i) {
            transaction::restore(cache[i], before[i]);
        }
        restore(state, head_before);
        throw;
    }
}

// Legacy 2-row verification entry point used by batch parity checks and W=1 batch fallback.
template<class Embed>
Step verify_mtp2(Weights& w, glm53::Parameters& trunk, Parameters& params,
                 std::span<glm53::Cache> cache, State& state,
                 uint32_t tok0, uint32_t draft1, int position, int context,
                 std::span<const uint32_t> eos, glm_schedule::Decode& schedule, Embed&& embed,
                 std::span<float> logits = {}) {
    return verify_mtp_k(w, trunk, params, cache, state, tok0, draft1, position, context,
                        2u, eos, schedule, std::forward<Embed>(embed), logits, 1);
}

}  // namespace vf::glm_mtp
