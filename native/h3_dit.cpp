// 50-layer single-stream DiT backbone for MiniMax-H3-Image.
// Numerical reference: huggingface/diffusers@9e047a04 (Apache-2.0) and
// sgl-project/sglang@4c7038ea (Apache-2.0, AdaLN precomputation cache).

#include "h3_dit.hpp"
#include "image_projection.hpp"
#include "metal_kernel.hpp"
#include "pinned_fd_reader.hpp"
#include "row_contiguous.hpp"
#include "stream_sync.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <mlx/memory.h>
#include <mlx/primitives.h>
#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace vf::h3 {
namespace {

std::atomic<uint64_t> g_h3_rms_adaln_hits{0};
std::atomic<uint64_t> g_h3_gated_residual_hits{0};
std::atomic<uint64_t> g_h3_gated_residual_rms_adaln_hits{0};
std::atomic<uint64_t> g_h3_qk_norm_partial_rope_pair_hits{0};
std::atomic<uint64_t> g_h3_packed_swiglu_hits{0};
thread_local std::optional<bool> g_h3_rms_adaln_wide_qualified_override;

std::atomic<uint64_t> g_adaln_memory_hits{0};
std::atomic<uint64_t> g_adaln_disk_hits{0};
std::atomic<uint64_t> g_adaln_misses{0};
std::atomic<uint64_t> g_adaln_disk_writes{0};
std::atomic<uint64_t> g_adaln_disk_rejects{0};
std::atomic<uint64_t> g_adaln_tensors_loaded{0};
std::atomic<uint64_t> g_adaln_tensors_skipped{0};
std::atomic<uint64_t> g_adaln_bytes_loaded{0};
std::atomic<uint64_t> g_adaln_bytes_skipped{0};
std::atomic<uint64_t> g_adaln_tmp_seq{0};

struct H3AdalnHostPayload {
    std::vector<uint16_t> data;
};

std::mutex g_adaln_cache_mutex;
std::vector<std::pair<H3AdalnCacheKey, H3AdalnHostPayload>> g_adaln_memory_cache;

constexpr char kH3AdalnCacheMagic[8] = {'V', 'F', 'A', 'D', 'A', 'L', 'N', '1'};
constexpr uint32_t kH3AdalnCacheVersion = 1;
constexpr size_t kH3AdalnMemoryCacheMaxEntries = 2;

bool is_h3_adaln_weight_name(std::string_view name, int num_layers) noexcept {
    if (name == "adaln_t_table" ||
        name == "time_embedder.linear_1.weight" ||
        name == "time_embedder.linear_1.bias" ||
        name == "time_embedder.linear_2.weight" ||
        name == "time_embedder.linear_2.bias" ||
        name == "norm_out.linear.weight" ||
        name == "norm_out.linear.bias" ||
        name == "final_layer.adaln_proj.linear.weight" ||
        name == "final_layer.adaln_proj.linear.bias") {
        return true;
    }
    if (num_layers <= 0) {
        return false;
    }
    std::string_view rest;
    constexpr std::string_view kDiffusersPrefix = "transformer_blocks.";
    constexpr std::string_view kComfyPrefix = "blocks.";
    if (name.size() > kDiffusersPrefix.size() &&
        name.compare(0, kDiffusersPrefix.size(), kDiffusersPrefix) == 0) {
        rest = name.substr(kDiffusersPrefix.size());
    } else if (name.size() > kComfyPrefix.size() &&
               name.compare(0, kComfyPrefix.size(), kComfyPrefix) == 0) {
        rest = name.substr(kComfyPrefix.size());
    } else {
        return false;
    }
    const size_t dot = rest.find('.');
    if (dot == std::string_view::npos || dot == 0) {
        return false;
    }
    const std::string_view idx_str = rest.substr(0, dot);
    if (idx_str.size() > 1 && idx_str[0] == '0') {
        return false;
    }
    int idx = 0;
    for (char ch : idx_str) {
        if (ch < '0' || ch > '9') {
            return false;
        }
        const int digit = ch - '0';
        if (idx > (num_layers - 1 - digit) / 10) {
            return false;
        }
        idx = idx * 10 + digit;
    }
    if (idx < 0 || idx >= num_layers) {
        return false;
    }
    const std::string_view suffix = rest.substr(dot);
    return suffix == ".adaln_proj.linear.weight" || suffix == ".adaln_proj.linear.bias";
}

bool is_comfy_h3_dit(const Weights& w) noexcept {
    return w.has("adaln_t_table") ||
           w.has("blocks.0.attn.qkv_proj.weight") ||
           w.has("blocks.0.attn.qkv_proj.weight_packed") ||
           w.has("video_patch_proj.weight") ||
           w.has("final_layer.video_out.weight");
}

Array h3_rank8_time_embed(const Weights& w, const std::vector<float>& timesteps) {
    if (timesteps.empty()) {
        throw std::runtime_error("Invalid empty timesteps for Rank-8 AdaLN table");
    }
    for (float t : timesteps) {
        if (!std::isfinite(t)) {
            throw std::runtime_error("Non-finite timestep for Rank-8 AdaLN table");
        }
    }
    const auto& raw_table = w.get("adaln_t_table");
    if (raw_table.ndim() != 2 || raw_table.shape(0) < 2 || raw_table.shape(1) != 8) {
        throw std::runtime_error("Invalid adaln_t_table shape (expected 2D [N>=2, 8])");
    }
    const int n_rows = raw_table.shape(0);
    const Array table_f32 = mx::contiguous(
        raw_table.dtype() == mx::float32 ? raw_table : mx::astype(raw_table, mx::float32));
    mx::eval(table_f32);
    mx::synchronize();
    const float* src = table_f32.data<float>();
    const size_t total_elems = static_cast<size_t>(n_rows) * 8u;
    for (size_t idx = 0; idx < total_elems; ++idx) {
        if (!std::isfinite(src[idx])) {
            throw std::runtime_error("Non-finite value in adaln_t_table");
        }
    }

    const int u = static_cast<int>(timesteps.size());
    std::vector<float> out(static_cast<size_t>(u) * 8u);
    const float max_pos = static_cast<float>(n_rows - 1);
    for (int i = 0; i < u; ++i) {
        const float tc = std::clamp(timesteps[static_cast<size_t>(i)], 0.0f, 1.0f);
        const float pos = tc * max_pos;
        const int i0 = std::min(static_cast<int>(std::floor(pos)), n_rows - 2);
        const float frac = pos - static_cast<float>(i0);
        const float* r0 = src + static_cast<size_t>(i0) * 8u;
        const float* r1 = src + static_cast<size_t>(i0 + 1) * 8u;
        float* dst = out.data() + static_cast<size_t>(i) * 8u;
        for (int c = 0; c < 8; ++c) {
            dst[c] = std::lerp(r0[c], r1[c], frac);
        }
    }
    return Array(out.data(), {u, 8}, mx::float32);
}

void sha256_update_bytes(CC_SHA256_CTX* ctx, const void* data, size_t len) noexcept {
    const auto* ptr = static_cast<const uint8_t*>(data);
    while (len > 0) {
        const size_t chunk = std::min(len, static_cast<size_t>(std::numeric_limits<CC_LONG>::max()));
        CC_SHA256_Update(ctx, ptr, static_cast<CC_LONG>(chunk));
        ptr += chunk;
        len -= chunk;
    }
}

void append_le_u32(std::vector<uint8_t>& dst, uint32_t v) {
    dst.push_back(static_cast<uint8_t>(v & 0xffu));
    dst.push_back(static_cast<uint8_t>((v >> 8) & 0xffu));
    dst.push_back(static_cast<uint8_t>((v >> 16) & 0xffu));
    dst.push_back(static_cast<uint8_t>((v >> 24) & 0xffu));
}

uint32_t read_le_u32(const uint8_t* src) noexcept {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) |
           (static_cast<uint32_t>(src[3]) << 24);
}

bool encode_adaln_cache_header(const H3AdalnCacheKey& key, std::vector<uint8_t>& out) {
    if (key.num_layers < 0 || key.hidden_size <= 0 || key.time_freq_dim <= 0 ||
        key.time_hidden_dim <= 0 || key.time_embed_dim <= 0 || key.timestep_bits.empty() ||
        key.timestep_bits.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    out.clear();
    out.reserve(68 + key.timestep_bits.size() * 4);
    out.insert(out.end(), std::begin(kH3AdalnCacheMagic), std::end(kH3AdalnCacheMagic));
    append_le_u32(out, kH3AdalnCacheVersion);
    append_le_u32(out, static_cast<uint32_t>(key.num_layers));
    append_le_u32(out, static_cast<uint32_t>(key.hidden_size));
    append_le_u32(out, static_cast<uint32_t>(key.time_freq_dim));
    append_le_u32(out, static_cast<uint32_t>(key.time_hidden_dim));
    append_le_u32(out, static_cast<uint32_t>(key.time_embed_dim));
    append_le_u32(out, static_cast<uint32_t>(key.timestep_bits.size()));
    out.insert(out.end(), key.weight_digest.begin(), key.weight_digest.end());
    for (uint32_t bits : key.timestep_bits) {
        append_le_u32(out, bits);
    }
    return true;
}

bool compute_adaln_payload_sizes(
    const H3AdalnCacheKey& key,
    size_t& block_elems_out,
    size_t& norm_elems_out,
    size_t& total_payload_bytes_out) noexcept {
    if (key.num_layers < 0 || key.hidden_size <= 0 || key.timestep_bits.empty()) {
        return false;
    }
    const uint64_t u = static_cast<uint64_t>(key.timestep_bits.size());
    const uint64_t d = static_cast<uint64_t>(key.hidden_size);
    const uint64_t layers = static_cast<uint64_t>(key.num_layers);
    if (u > (std::numeric_limits<uint64_t>::max() / 18ull) ||
        (u * 18ull) > (std::numeric_limits<uint64_t>::max() / d)) {
        return false;
    }
    const uint64_t block_elems = u * 18ull * d;
    const uint64_t norm_elems = u * 2ull * d;
    if (layers > 0 && block_elems > (std::numeric_limits<uint64_t>::max() / layers)) {
        return false;
    }
    const uint64_t total_blocks_elems = layers * block_elems;
    if (total_blocks_elems > std::numeric_limits<uint64_t>::max() - norm_elems) {
        return false;
    }
    const uint64_t total_elems = total_blocks_elems + norm_elems;
    if (total_elems > (std::numeric_limits<size_t>::max() / sizeof(uint16_t))) {
        return false;
    }
    block_elems_out = static_cast<size_t>(block_elems);
    norm_elems_out = static_cast<size_t>(norm_elems);
    total_payload_bytes_out = static_cast<size_t>(total_elems * sizeof(uint16_t));
    return true;
}

struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f) noexcept : fd(f) {}
    ~ScopedFd() {
        if (fd >= 0) {
            ::close(fd);
        }
    }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    int release() noexcept {
        int out = fd;
        fd = -1;
        return out;
    }
};

bool write_all_fd(int fd, const uint8_t* data, size_t len) noexcept {
    while (len > 0) {
        const ssize_t n = ::write(fd, data, len);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            return false;
        }
        data += static_cast<size_t>(n);
        len -= static_cast<size_t>(n);
    }
    return true;
}

bool read_all_fd(int fd, uint8_t* data, size_t len) noexcept {
    while (len > 0) {
        const ssize_t n = ::read(fd, data, len);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            return false;
        }
        data += static_cast<size_t>(n);
        len -= static_cast<size_t>(n);
    }
    return true;
}

H3AdalnTable materialize_adaln_table_from_host(
    const H3AdalnCacheKey& key,
    const std::vector<uint16_t>& payload_buf,
    size_t block_elems) {
    H3AdalnTable table;
    table.timesteps.reserve(key.timestep_bits.size());
    for (uint32_t bits : key.timestep_bits) {
        table.timesteps.push_back(std::bit_cast<float>(bits));
    }
    const int u = static_cast<int>(key.timestep_bits.size());
    const uint16_t* cursor = payload_buf.data();
    table.blocks.reserve(static_cast<size_t>(key.num_layers));
    std::vector<Array> to_eval;
    to_eval.reserve(static_cast<size_t>(key.num_layers) + 1);
    for (int i = 0; i < key.num_layers; ++i) {
        Array raw(cursor, {u, 3, 6, key.hidden_size}, mx::uint16);
        Array bf = mx::view(raw, mx::bfloat16);
        to_eval.push_back(bf);
        table.blocks.push_back(std::move(bf));
        cursor += block_elems;
    }
    Array raw_norm(cursor, {u, 2, key.hidden_size}, mx::uint16);
    table.norm_out = mx::view(raw_norm, mx::bfloat16);
    to_eval.push_back(table.norm_out);
    mx::eval(to_eval);
    mx::synchronize();
    return table;
}

void insert_adaln_memory_cache_locked(const H3AdalnCacheKey& key, H3AdalnHostPayload payload) {
    for (auto it = g_adaln_memory_cache.begin(); it != g_adaln_memory_cache.end(); ++it) {
        if (it->first == key) {
            it->second = std::move(payload);
            if (std::next(it) != g_adaln_memory_cache.end()) {
                auto entry = std::move(*it);
                g_adaln_memory_cache.erase(it);
                g_adaln_memory_cache.push_back(std::move(entry));
            }
            return;
        }
    }
    if (g_adaln_memory_cache.size() >= kH3AdalnMemoryCacheMaxEntries) {
        g_adaln_memory_cache.erase(g_adaln_memory_cache.begin());
    }
    g_adaln_memory_cache.emplace_back(key, std::move(payload));
}

// Set VESPERFORGE_H3_DIT_FUSED=0 to disable fused H3 DiT Metal kernels and
// compiled SwiGLU for A/B runs.
bool h3_dit_fused_enabled() {
    const char* v = std::getenv("VESPERFORGE_H3_DIT_FUSED");
    return !(v && v[0] == '0' && v[1] == '\0');
}

bool h3_rms_adaln_width_supported(int d) noexcept {
    return d >= 128 && d <= 8192 && (d % 128 == 0);
}

bool is_h3_mod_vec(const Array& m, int d) noexcept {
    return (m.ndim() == 1 && m.shape(0) == d) ||
           (m.ndim() == 2 && m.shape(0) == 1 && m.shape(1) == d);
}

inline constexpr auto kH3RmsAdalnDualSrc = R"metal(
    #pragma clang fp contract(off)
    const size_t row = size_t(threadgroup_position_in_grid.y);
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const size_t row_base = row * size_t(D);
    const size_t stride = size_t(TG_SIZE) * 4ul;

    float squares = 0.0f;
    for (size_t base = size_t(tid) * 4ul; base < size_t(D); base += stride) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4u; ++i) {
            const float xi = float(x[row_base + base + size_t(i)]);
            squares = metal::fma(xi, xi, squares);
        }
    }
    const float sg_squares = simd_sum(squares);
    threadgroup float sums[32];
    if (lane == 0u) {
        sums[sg] = sg_squares;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float v = (lane < uint(SG_COUNT)) ? sums[lane] : 0.0f;
    const float sum = simd_sum(v);
    const float inv_rms = metal::precise::rsqrt(sum / float(D) + eps);

    const bool is_img = (row >= size_t(n_txt));
    const device bfloat* g_ptr = is_img ? g_img : g_txt;
    const device bfloat* b_ptr = is_img ? b_img : b_txt;

    for (size_t base = size_t(tid) * 4ul; base < size_t(D); base += stride) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4u; ++i) {
            const size_t col = base + size_t(i);
            const float xi = float(x[row_base + col]);
            const bfloat h = bfloat(xi * inv_rms) * norm_w[col];
            const bfloat sc = bfloat(1.0f + float(g_ptr[col]));
            const bfloat prod = bfloat(float(h) * float(sc));
            out[row_base + col] = bfloat(float(prod) + float(b_ptr[col]));
        }
    }
)metal";

inline constexpr auto kH3GatedResidualDualSrc = R"metal(
    #pragma clang fp contract(off)
    const size_t col0 = size_t(thread_position_in_grid.x) * 4ul;
    const size_t row = size_t(thread_position_in_grid.y);
    if (col0 >= size_t(D)) return;
    const size_t base = row * size_t(D) + col0;
    const device bfloat* a_ptr = (row >= size_t(n_txt)) ? a_img : a_txt;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4u; ++i) {
        const size_t idx = base + size_t(i);
        const size_t c = col0 + size_t(i);
        const bfloat prod = bfloat(float(a_ptr[c]) * float(delta[idx]));
        out[idx] = bfloat(float(x[idx]) + float(prod));
    }
)metal";

inline constexpr auto kH3GatedResidualRmsAdalnDualSrc = R"metal(
    #pragma clang fp contract(off)
    const size_t row = size_t(threadgroup_position_in_grid.y);
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    constexpr size_t D4 = size_t(D) >> 2;
    const size_t row_base4 = row * D4;

    const bool is_img = (row >= size_t(n_txt));
    const device packed_bfloat4* x4 = (const device packed_bfloat4*)x + row_base4;
    const device packed_bfloat4* d4 = (const device packed_bfloat4*)delta + row_base4;
    const device packed_bfloat4* a4 = (const device packed_bfloat4*)(is_img ? a_img : a_txt);
    device packed_bfloat4* xo4 = (device packed_bfloat4*)x_out + row_base4;

    float4 xv[MAX_ITERS];
    float squares = 0.0f;
    #pragma clang loop unroll(full)
    for (uint it = 0u; it < uint(MAX_ITERS); ++it) {
        const size_t col4 = size_t(tid) + size_t(it) * size_t(TG_SIZE);
        if (col4 < D4) {
            const float4 bx = float4(x4[col4]);
            const float4 bd = float4(d4[col4]);
            const float4 ba = float4(a4[col4]);
            const bfloat4 prod = bfloat4(ba * bd);
            const bfloat4 xnew = bfloat4(bx + float4(prod));
            xo4[col4] = packed_bfloat4(xnew);
            const float4 fx = float4(xnew);
            xv[it] = fx;
            squares = metal::fma(fx.x, fx.x, squares);
            squares = metal::fma(fx.y, fx.y, squares);
            squares = metal::fma(fx.z, fx.z, squares);
            squares = metal::fma(fx.w, fx.w, squares);
        }
    }
    const float sg_squares = simd_sum(squares);
    threadgroup float sums[32];
    if (lane == 0u) {
        sums[sg] = sg_squares;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float v = (lane < uint(SG_COUNT)) ? sums[lane] : 0.0f;
    const float sum = simd_sum(v);
    const float inv_rms = metal::precise::rsqrt(sum / float(D) + eps);

    const device packed_bfloat4* nw4 = (const device packed_bfloat4*)norm_w;
    const device packed_bfloat4* g4 = (const device packed_bfloat4*)(is_img ? g_img : g_txt);
    const device packed_bfloat4* b4 = (const device packed_bfloat4*)(is_img ? b_img : b_txt);
    device packed_bfloat4* ho4 = (device packed_bfloat4*)h_out + row_base4;

    #pragma clang loop unroll(full)
    for (uint it = 0u; it < uint(MAX_ITERS); ++it) {
        const size_t col4 = size_t(tid) + size_t(it) * size_t(TG_SIZE);
        if (col4 < D4) {
            const bfloat4 nw = bfloat4(nw4[col4]);
            const float4 gv = float4(g4[col4]);
            const float4 bv = float4(b4[col4]);
            const bfloat4 h = nw * bfloat4(xv[it] * inv_rms);
            const bfloat4 sc = bfloat4(1.0f + gv);
            const bfloat4 prod = bfloat4(float4(h) * float4(sc));
            ho4[col4] = packed_bfloat4(bfloat4(float4(prod) + bv));
        }
    }
)metal";

inline constexpr auto kH3QkNormPartialRopePackPairSrc = R"metal(
    #pragma clang fp contract(off)
    const size_t h = size_t(threadgroups_per_grid.y) >> 1;
    const size_t n = size_t(threadgroups_per_grid.z);
    const size_t h_idx = size_t(threadgroup_position_in_grid.y);
    const size_t row = size_t(threadgroup_position_in_grid.z);
    const uint lane = thread_index_in_simdgroup;
    const bool is_k = (h_idx >= h);
    const size_t head = is_k ? (h_idx - h) : h_idx;

    const device bfloat* in_ptr = is_k ? k_in : q_in;
    const device bfloat* nw_ptr = is_k ? k_norm_w : q_norm_w;
    device bfloat* out_ptr = is_k ? k_out : q_out;

    const size_t in_base = (row * h + head) * 128ul;
    const packed_bfloat4 xv = *(const device packed_bfloat4*)(in_ptr + in_base + size_t(lane) * 4ul);
    const packed_bfloat4 nwv = *(const device packed_bfloat4*)(nw_ptr + size_t(lane) * 4ul);
    float x_vals[4];
    float sq = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4u; ++i) {
        const float xi = float(xv[i]);
        x_vals[i] = xi;
        sq = metal::fma(xi, xi, sq);
    }
    const float sum = simd_sum(sq);
    const float inv_rms = metal::precise::rsqrt(sum / 128.0f + eps);

    threadgroup bfloat smem[128];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4u; ++i) {
        const uint col = lane * 4u + i;
        smem[col] = bfloat(x_vals[i] * inv_rms) * nwv[i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const size_t out_base = (head * n + row) * 128ul;
    const size_t cs_base = row * 48ul;
    packed_bfloat4 ov;
    if (lane < 12u) {
        const uint col0 = lane * 4u;
        const float4 c = *(const device packed_float4*)(cos_t + cs_base + size_t(col0));
        const float4 s = *(const device packed_float4*)(sin_t + cs_base + size_t(col0));
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4u; ++i) {
            const float x1 = float(smem[col0 + i]);
            const float x2 = float(smem[col0 + i + 48u]);
            ov[i] = bfloat(x1 * c[i] - x2 * s[i]);
        }
    } else if (lane < 24u) {
        const uint col0 = lane * 4u;
        const uint f0 = col0 - 48u;
        const float4 c = *(const device packed_float4*)(cos_t + cs_base + size_t(f0));
        const float4 s = *(const device packed_float4*)(sin_t + cs_base + size_t(f0));
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4u; ++i) {
            const float x1 = float(smem[f0 + i]);
            const float x2 = float(smem[col0 + i]);
            ov[i] = bfloat(x2 * c[i] + x1 * s[i]);
        }
    } else {
        const uint col0 = lane * 4u;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4u; ++i) {
            ov[i] = smem[col0 + i];
        }
    }
    *(device packed_bfloat4*)(out_ptr + out_base + size_t(lane) * 4ul) = ov;
)metal";

Array h3_rms_adaln_dual_launch(const Array& x, const Array& norm_w,
                               const Array& g_txt, const Array& b_txt,
                               const Array& g_img, const Array& b_img,
                               int n_txt, float eps) {
    const int rows = x.shape(0);
    const int d = x.shape(1);
    const int tg_size = (d >= 4096) ? 1024 : (d / 4);
    const int sg_count = tg_size / 32;
    static const auto kernel = vf::metal_kernel(
        "vf_h3_rms_adaln_dual",
        {"x", "norm_w", "g_txt", "b_txt", "g_img", "b_img", "n_txt", "eps"},
        {"out"},
        kH3RmsAdalnDualSrc,
        "",
        true,
        false);
    return kernel(
        {x, norm_w, g_txt, b_txt, g_img, b_img, Array(n_txt, mx::int32), Array(eps, mx::float32)},
        {x.shape()},
        {mx::bfloat16},
        {tg_size, rows, 1},
        {tg_size, 1, 1},
        {{"D", d}, {"TG_SIZE", tg_size}, {"SG_COUNT", sg_count}},
        std::nullopt,
        false,
        {})[0];
}

// Verify once per width above 4096 that the active GPU matches stock MLX
// looped BF16 RMSNorm reduction order bit for bit across all 31 sub-1024 SIMD
// threadgroup caps before admitting wide fused paths.
bool h3_rms_adaln_wide_qualified(int d) {
    if (!h3_rms_adaln_width_supported(d)) {
        return false;
    }
    if (d <= 4096) {
        return true;
    }
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    if (g_h3_rms_adaln_wide_qualified_override.has_value()) {
        return *g_h3_rms_adaln_wide_qualified_override;
    }
    static std::mutex cache_mu;
    static std::unordered_map<int, bool> cache;
    {
        std::lock_guard<std::mutex> lock(cache_mu);
        if (const auto it = cache.find(d); it != cache.end()) {
            return it->second;
        }
    }
    bool ok = false;
    try {
        constexpr int kCapRows = 31;
        constexpr int kRowA = 31;
        constexpr int kRowB = 32;
        constexpr int kProbeRows = 33;
        constexpr float kProbeEps = 1e-5f;
        constexpr size_t kWitnessStart = 8;
        constexpr size_t kWitnessCount = 120; // col in [8..127], strictly below k=0 stride_col 128

        auto bf16_to_f32 = [](uint16_t b) -> float {
            const uint32_t u = static_cast<uint32_t>(b) << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, sizeof(f));
            return f;
        };
        auto f32_to_bits = [](float f) -> uint32_t {
            uint32_t u = 0;
            std::memcpy(&u, &f, sizeof(u));
            return u;
        };
        auto f32_to_bf16_rne = [&](float f) -> uint16_t {
            const uint32_t u = f32_to_bits(f);
            const uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
            return static_cast<uint16_t>((u + rounding) >> 16);
        };
        auto shift_ulp = [&](float f, int delta) -> float {
            const uint32_t u = static_cast<uint32_t>(
                static_cast<int64_t>(f32_to_bits(f)) + static_cast<int64_t>(delta));
            float out = 0.0f;
            std::memcpy(&out, &u, sizeof(out));
            return out;
        };

        struct ProbeCandidate {
            float big = 0.0f;
            float bal = 0.0f;
            float inv_a = 0.0f;
            bool valid = false;
        };
        constexpr int kTargetOffsets[9] = {0, -1, 1, -2, 2, -3, 3, -4, 4};
        constexpr int kCandidateSlots = 9;
        ProbeCandidate candidates[kCandidateSlots]{};
        int found_slots = 0;

        float witness_vals[128];
        for (int m = 0; m < 128; ++m) {
            witness_vals[m] = bf16_to_f32(static_cast<uint16_t>(0x3300u | static_cast<uint16_t>(m)));
        }

        const float fd = static_cast<float>(d);
        for (uint16_t b1 = 0x4580u; b1 <= 0x4590u && found_slots < kCandidateSlots; ++b1) {
            const float big = bf16_to_f32(b1);
            const float big2 = big * big;
            for (uint16_t b2 = 0x4400u; b2 <= 0x4560u && found_slots < kCandidateSlots; ++b2) {
                const float bal = bf16_to_f32(b2);
                const float s_fma = std::fmaf(bal, bal, big2);
                const float s_add = big2 + bal * bal;
                if (s_fma != s_add || s_fma < 16777216.0f || s_fma >= 33554432.0f) {
                    continue;
                }
                if ((f32_to_bits(s_fma) & 1u) != 0u) {
                    continue;
                }
                const float mean_a = s_fma / fd + kProbeEps;
                const float mean_b = (s_fma + 4.0f) / fd + kProbeEps;
                const float inv_a = static_cast<float>(1.0 / std::sqrt(static_cast<double>(mean_a)));
                const float inv_b = static_cast<float>(1.0 / std::sqrt(static_cast<double>(mean_b)));
                bool pair_used = false;
                for (int m = 0; m < 128 && found_slots < kCandidateSlots && !pair_used; ++m) {
                    const float pa = witness_vals[m] * inv_a;
                    const float pb = witness_vals[m] * inv_b;
                    for (int slot = 0; slot < kCandidateSlots; ++slot) {
                        if (!candidates[slot].valid &&
                            f32_to_bf16_rne(shift_ulp(pa, kTargetOffsets[slot])) !=
                                f32_to_bf16_rne(shift_ulp(pb, kTargetOffsets[slot]))) {
                            candidates[slot] = {big, bal, inv_a, true};
                            ++found_slots;
                            pair_used = true;
                            break;
                        }
                    }
                }
            }
        }

        const Array nw_bf16 = mx::ones({d}, mx::bfloat16);
        const Array zeros_bf16 = mx::zeros({1, d}, mx::bfloat16);
        const size_t stride_d = static_cast<size_t>(d);

        for (const auto& cand : candidates) {
            if (!cand.valid) {
                continue;
            }
            std::vector<int> order(128);
            for (int m = 0; m < 128; ++m) {
                order[static_cast<size_t>(m)] = m;
            }
            std::sort(order.begin(), order.end(), [&](int lhs, int rhs) {
                const int dl = std::abs(
                    static_cast<int>(f32_to_bits(witness_vals[lhs] * cand.inv_a) & 0xFFFFu) - 0x8000);
                const int dr = std::abs(
                    static_cast<int>(f32_to_bits(witness_vals[rhs] * cand.inv_a) & 0xFFFFu) - 0x8000);
                return dl < dr;
            });

            std::vector<float> x_vals(static_cast<size_t>(kProbeRows) * stride_d, 0.0f);
            auto fill_base = [&](size_t row_off) {
                x_vals[row_off + 0] = cand.big;
                x_vals[row_off + 1] = cand.bal;
                for (size_t w = 0; w < kWitnessCount; ++w) {
                    x_vals[row_off + kWitnessStart + w] = witness_vals[order[w]];
                }
            };
            for (int k = 0; k < kCapRows; ++k) {
                const int cap_threads = 32 * (k + 1);
                const size_t row_off = static_cast<size_t>(k) * stride_d;
                fill_base(row_off);
                const size_t stride_col = static_cast<size_t>(4 * cap_threads);
                for (size_t j = 0; j < 4; ++j) {
                    x_vals[row_off + stride_col + j] = 1.0f;
                }
            }
            fill_base(static_cast<size_t>(kRowA) * stride_d);
            fill_base(static_cast<size_t>(kRowB) * stride_d);
            x_vals[static_cast<size_t>(kRowB) * stride_d + 4] = 2.0f;

            const Array x_probe = mx::astype(
                Array(x_vals.data(), {kProbeRows, d}, mx::float32), mx::bfloat16);
            const Array ref_bf16 = mx::contiguous(mx::fast::rms_norm(x_probe, nw_bf16, kProbeEps));
            const Array ref_raw = mx::view(ref_bf16, mx::uint16);
            mx::eval(ref_raw);
            mx::synchronize();

            const uint16_t* ref_ptr = ref_raw.data<uint16_t>();
            size_t witness_col = stride_d;
            uint16_t bits_b = 0;
            for (size_t w = 0; w < kWitnessCount; ++w) {
                const size_t col = kWitnessStart + w;
                const uint16_t ba = ref_ptr[static_cast<size_t>(kRowA) * stride_d + col];
                const uint16_t bb = ref_ptr[static_cast<size_t>(kRowB) * stride_d + col];
                if (ba != bb) {
                    witness_col = col;
                    bits_b = bb;
                    break;
                }
            }
            if (witness_col == stride_d) {
                continue;
            }

            bool all_caps_full = true;
            for (int k = 0; k < kCapRows; ++k) {
                if (ref_ptr[static_cast<size_t>(k) * stride_d + witness_col] != bits_b) {
                    all_caps_full = false;
                    break;
                }
            }
            if (!all_caps_full) {
                ok = false;
                break;
            }

            const Array one = mx::astype(Array(1.0f), mx::bfloat16);
            const Array ref_out = mx::contiguous(ref_bf16 * (one + zeros_bf16) + zeros_bf16);
            const Array got_out = mx::contiguous(
                h3_rms_adaln_dual_launch(
                    x_probe, nw_bf16, zeros_bf16, zeros_bf16, zeros_bf16, zeros_bf16, 16, kProbeEps));
            mx::eval(ref_out, got_out);
            mx::synchronize();
            ok = ref_out.shape() == got_out.shape() &&
                 ref_out.dtype() == got_out.dtype() &&
                 ref_out.nbytes() == got_out.nbytes() &&
                 std::memcmp(ref_out.data<void>(), got_out.data<void>(), ref_out.nbytes()) == 0;
            break;
        }
    } catch (...) {
        ok = false;
    }
    std::lock_guard<std::mutex> lock(cache_mu);
    cache[d] = ok;
    return ok;
}

Array stock_h3_rms_adaln_dual(const Array& x, const Array& norm_w,
                              const Array& g_txt, const Array& b_txt,
                              const Array& g_img, const Array& b_img,
                              int n_txt, float eps) {
    const int n = x.shape(0);
    const int d = x.shape(1);
    const auto h = mx::fast::rms_norm(x, norm_w, eps);
    const auto h_txt = mx::slice(h, {0, 0}, {n_txt, d});
    const auto h_img = mx::slice(h, {n_txt, 0}, {n, d});
    const auto one = mx::astype(Array(1.0f), mx::bfloat16);
    const auto out_txt = h_txt * (one + g_txt) + b_txt;
    const auto out_img = h_img * (one + g_img) + b_img;
    return mx::concatenate({out_txt, out_img}, 0);
}

Array stock_h3_gated_residual_dual(const Array& x, const Array& delta,
                                   const Array& a_txt, const Array& a_img, int n_txt) {
    const int n = x.shape(0);
    const int d = x.shape(1);
    const auto d_txt = mx::slice(delta, {0, 0}, {n_txt, d});
    const auto d_img = mx::slice(delta, {n_txt, 0}, {n, d});
    return x + mx::concatenate({a_txt * d_txt, a_img * d_img}, 0);
}

Array stock_h3_qk_norm_partial_rope_pack(const Array& x, const Array& norm_w,
                                         const Array& cos_t, const Array& sin_t, float eps) {
    const int n = x.shape(0);
    const int h = x.shape(1);
    const int dim = x.shape(2);
    const int half_rot = cos_t.shape(2);
    const int rot_dim = 2 * half_rot;
    auto q = mx::fast::rms_norm(x, norm_w, eps);
    const auto x1 = mx::astype(mx::slice(q, {0, 0, 0}, {n, h, half_rot}), mx::float32);
    const auto x2 = mx::astype(mx::slice(q, {0, 0, half_rot}, {n, h, rot_dim}), mx::float32);
    const auto r1 = mx::astype(x1 * cos_t - x2 * sin_t, q.dtype());
    const auto r2 = mx::astype(x2 * cos_t + x1 * sin_t, q.dtype());
    Array rot(0.0f);
    if (rot_dim == dim) {
        rot = mx::concatenate({r1, r2}, -1);
    } else {
        const auto pass = mx::slice(q, {0, 0, rot_dim}, {n, h, dim});
        rot = mx::concatenate({r1, r2, pass}, -1);
    }
    return mx::transpose(mx::expand_dims(rot, 0), {0, 2, 1, 3});
}

Array silu(const Array& x) {
    return x * mx::sigmoid(x);
}

Array affine_rms(const Weights& w, const Array& x, const std::string& prefix, float eps) {
    return mx::fast::rms_norm(x, w.get(prefix + ".weight"), eps);
}

Array linear_bias_fp32(const Weights& w, const Array& x, const std::string& prefix) {
    const auto x32 = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
    const auto& wt = w.get(prefix + ".weight");
    const auto wt32 = wt.dtype() == mx::float32 ? wt : mx::astype(wt, mx::float32);
    auto y = mx::matmul(x32, mx::transpose(wt32));
    if (w.has(prefix + ".bias")) {
        const auto& b = w.get(prefix + ".bias");
        y = y + (b.dtype() == mx::float32 ? b : mx::astype(b, mx::float32));
    }
    return y;
}

Array linear_with_optional_bias(const Weights& w, const Array& x, const std::string& prefix) {
    auto y = w.linear(x, prefix);
    if (w.has(prefix + ".bias")) {
        const auto& b = w.get(prefix + ".bias");
        y = y + (b.dtype() == y.dtype() ? b : mx::astype(b, y.dtype()));
    }
    return y;
}

std::string block_prefix(int index, bool comfy) {
    return (comfy ? "blocks." : "transformer_blocks.") + std::to_string(index);
}

std::string refiner_block_prefix(int index, bool comfy) {
    return (comfy ? "token_refiner.blocks." : "token_refiner.refiner_blocks.") + std::to_string(index);
}

Array sdpa_bidirectional(const Array& q, const Array& k, const Array& v, float scale) {
    // q/k/v: [N, H, D_h] -> [1, H, N, D_h], never materializing [H, N, N].
    const auto pack = [](const Array& a) {
        return mx::transpose(mx::expand_dims(a, 0), {0, 2, 1, 3});
    };
    const auto y = mx::fast::scaled_dot_product_attention(pack(q), pack(k), pack(v), scale, -1, "");
    return mx::reshape(mx::transpose(y, {0, 2, 1, 3}), {q.shape(0), q.shape(1) * q.shape(2)});
}

// Diffusers SwiGLU FFN uses [value, gate]; Comfy mlp.fc1 uses [gate, up].
Array swiglu_ffn(const Weights& w, const Array& x, const std::string& ff_prefix,
                 int ffn_size, bool comfy) {
    if (comfy) {
        const auto uv = vf::image_proj::linear_auto(x, w, ff_prefix + ".fc1");
        return vf::image_proj::linear_auto(
            h3_packed_swiglu_gate_first(uv, ffn_size), w, ff_prefix + ".fc2");
    }
    const auto uv = vf::image_proj::linear_auto(x, w, ff_prefix + ".net.0.proj");
    return vf::image_proj::linear_auto(h3_packed_swiglu(uv, ffn_size), w, ff_prefix + ".net.2");
}

Array block_attention(const Weights& w, const Array& x, const std::string& attn_prefix,
                      const H3RopeTable* rope, const H3DitConfig& cfg, bool comfy) {
    const int n = x.shape(0);
    const int inner = cfg.num_heads * cfg.head_dim;
    Array q(0.0f);
    Array k(0.0f);
    Array v(0.0f);
    std::string out_prefix;
    if (comfy) {
        const auto qkv = vf::image_proj::linear_auto(x, w, attn_prefix + ".qkv_proj");
        if (qkv.ndim() != 2 || qkv.shape(0) != n || qkv.shape(1) != 3 * inner) {
            throw std::runtime_error("Invalid Comfy qkv_proj output shape at " + attn_prefix);
        }
        q = mx::reshape(mx::contiguous(mx::slice(qkv, {0, 0}, {n, inner})),
                        {n, cfg.num_heads, cfg.head_dim});
        k = mx::reshape(mx::contiguous(mx::slice(qkv, {0, inner}, {n, 2 * inner})),
                        {n, cfg.num_heads, cfg.head_dim});
        v = mx::reshape(mx::contiguous(mx::slice(qkv, {0, 2 * inner}, {n, 3 * inner})),
                        {n, cfg.num_heads, cfg.head_dim});
        out_prefix = attn_prefix + ".out_proj";
    } else {
        q = mx::reshape(vf::image_proj::linear_auto(x, w, attn_prefix + ".to_q"),
                        {n, cfg.num_heads, cfg.head_dim});
        k = mx::reshape(vf::image_proj::linear_auto(x, w, attn_prefix + ".to_k"),
                        {n, cfg.num_heads, cfg.head_dim});
        v = mx::reshape(vf::image_proj::linear_auto(x, w, attn_prefix + ".to_v"),
                        {n, cfg.num_heads, cfg.head_dim});
        out_prefix = attn_prefix + ".to_out.0";
    }

    const auto& q_norm_w = w.get(attn_prefix + (comfy ? ".q_norm.weight" : ".norm_q.weight"));
    const auto& k_norm_w = w.get(attn_prefix + (comfy ? ".k_norm.weight" : ".norm_k.weight"));
    const float scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    const bool rope_shape_ok =
        rope &&
        rope->cos.ndim() == 3 && rope->cos.shape(0) == n &&
        rope->cos.shape(1) == 1 && rope->cos.shape(2) == 3 * cfg.rope_axes_freqs &&
        rope->sin.ndim() == 3 && rope->sin.shape(0) == n &&
        rope->sin.shape(1) == 1 && rope->sin.shape(2) == 3 * cfg.rope_axes_freqs &&
        rope->cos.dtype() == mx::float32 && rope->sin.dtype() == mx::float32;
    if (rope_shape_ok && h3_dit_fused_enabled() && mx::default_device() == mx::Device::gpu &&
        cfg.head_dim == 128 && cfg.rope_axes_freqs == 16 &&
        q.dtype() == mx::bfloat16 && k.dtype() == mx::bfloat16 &&
        q_norm_w.dtype() == mx::bfloat16 && k_norm_w.dtype() == mx::bfloat16) {
        const auto [q_packed, k_packed] = h3_qk_norm_partial_rope_pack_pair(
            q, k, q_norm_w, k_norm_w, rope->cos, rope->sin, cfg.rms_eps);
        const auto v_packed = mx::transpose(mx::expand_dims(v, 0), {0, 2, 1, 3});
        const auto y = mx::fast::scaled_dot_product_attention(q_packed, k_packed, v_packed, scale, -1, "");
        const auto attended = mx::reshape(mx::transpose(y, {0, 2, 1, 3}), {n, inner});
        return vf::image_proj::linear_auto(attended, w, out_prefix);
    }

    q = mx::fast::rms_norm(q, q_norm_w, cfg.rms_eps);
    k = mx::fast::rms_norm(k, k_norm_w, cfg.rms_eps);

    if (rope) {
        q = apply_h3_partial_rope(q, *rope, cfg);
        k = apply_h3_partial_rope(k, *rope, cfg);
    }

    const auto attended = sdpa_bidirectional(q, k, v, scale);
    return vf::image_proj::linear_auto(attended, w, out_prefix);
}

Array patchify_latent(const Array& latent, int patch_size) {
    // latent: [1, C, H_lat, W_lat] -> [H_p * W_p, C * p * p]
    const int c = latent.shape(1);
    const int h_lat = latent.shape(2);
    const int w_lat = latent.shape(3);
    if (h_lat % patch_size != 0 || w_lat % patch_size != 0) {
        throw std::runtime_error("Latent dimensions must be divisible by patch_size");
    }
    const int hp = h_lat / patch_size;
    const int wp = w_lat / patch_size;
    auto x = mx::reshape(latent, {c, hp, patch_size, wp, patch_size});
    x = mx::transpose(x, {1, 3, 0, 2, 4});
    return mx::reshape(x, {hp * wp, c * patch_size * patch_size});
}

Array unpatchify_latent(const Array& tokens, int c, int lat_h, int lat_w, int patch_size) {
    // tokens: [H_p * W_p, C * p * p] -> [1, C, lat_h, lat_w]
    const int hp = lat_h / patch_size;
    const int wp = lat_w / patch_size;
    auto x = mx::reshape(tokens, {hp, wp, c, patch_size, patch_size});
    x = mx::transpose(x, {2, 0, 3, 1, 4});
    return mx::reshape(x, {1, c, lat_h, lat_w});
}

std::vector<std::filesystem::path> collect_shards(const std::filesystem::path& path) {
    if (std::filesystem::is_regular_file(path)) {
        return {path};
    }
    if (!std::filesystem::is_directory(path)) {
        throw std::runtime_error("H3 DiT path does not exist: " + path.string());
    }
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(path)) {
        if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());
    if (files.empty()) {
        throw std::runtime_error("No .safetensors files found in " + path.string());
    }
    return files;
}

} // namespace

H3DitFusedHitCounts h3_dit_fused_hit_counts() noexcept {
    return H3DitFusedHitCounts{
        .rms_adaln = g_h3_rms_adaln_hits.load(std::memory_order_relaxed),
        .gated_residual = g_h3_gated_residual_hits.load(std::memory_order_relaxed),
        .gated_residual_rms_adaln = g_h3_gated_residual_rms_adaln_hits.load(std::memory_order_relaxed),
        .qk_norm_partial_rope_pair = g_h3_qk_norm_partial_rope_pair_hits.load(std::memory_order_relaxed),
        .packed_swiglu = g_h3_packed_swiglu_hits.load(std::memory_order_relaxed),
    };
}

void reset_h3_dit_fused_hit_counts() noexcept {
    g_h3_rms_adaln_hits.store(0, std::memory_order_relaxed);
    g_h3_gated_residual_hits.store(0, std::memory_order_relaxed);
    g_h3_gated_residual_rms_adaln_hits.store(0, std::memory_order_relaxed);
    g_h3_qk_norm_partial_rope_pair_hits.store(0, std::memory_order_relaxed);
    g_h3_packed_swiglu_hits.store(0, std::memory_order_relaxed);
}

void set_h3_rms_adaln_wide_qualified_override_for_test(std::optional<bool> value) noexcept {
    g_h3_rms_adaln_wide_qualified_override = value;
}

bool h3_rms_adaln_wide_qualified_for_test(int d) {
    return h3_rms_adaln_wide_qualified(d);
}

Array h3_rms_adaln_dual(const Array& x, const Array& norm_w,
                        const Array& g_txt, const Array& b_txt,
                        const Array& g_img, const Array& b_img,
                        int n_txt, float eps) {
    if (h3_dit_fused_enabled() && mx::default_device() == mx::Device::gpu &&
        x.ndim() == 2 && x.shape(0) > 0 && x.shape(1) >= 8 && n_txt >= 0 && n_txt <= x.shape(0) &&
        x.dtype() == mx::bfloat16 && norm_w.dtype() == mx::bfloat16 &&
        g_txt.dtype() == mx::bfloat16 && b_txt.dtype() == mx::bfloat16 &&
        g_img.dtype() == mx::bfloat16 && b_img.dtype() == mx::bfloat16 &&
        norm_w.ndim() == 1 && norm_w.shape(0) == x.shape(1) &&
        is_h3_mod_vec(g_txt, x.shape(1)) &&
        is_h3_mod_vec(b_txt, x.shape(1)) &&
        is_h3_mod_vec(g_img, x.shape(1)) &&
        is_h3_mod_vec(b_img, x.shape(1)) &&
        h3_rms_adaln_wide_qualified(x.shape(1))) {
        g_h3_rms_adaln_hits.fetch_add(1, std::memory_order_relaxed);
        return h3_rms_adaln_dual_launch(x, norm_w, g_txt, b_txt, g_img, b_img, n_txt, eps);
    }
    return stock_h3_rms_adaln_dual(x, norm_w, g_txt, b_txt, g_img, b_img, n_txt, eps);
}

Array h3_gated_residual_dual(const Array& x, const Array& delta,
                             const Array& a_txt, const Array& a_img, int n_txt) {
    if (h3_dit_fused_enabled() && mx::default_device() == mx::Device::gpu &&
        x.ndim() == 2 && delta.ndim() == 2 && x.shape() == delta.shape() &&
        x.shape(0) > 0 && x.shape(1) >= 8 && (x.shape(1) % 4 == 0) &&
        n_txt >= 0 && n_txt <= x.shape(0) &&
        x.dtype() == mx::bfloat16 && delta.dtype() == mx::bfloat16 &&
        a_txt.dtype() == mx::bfloat16 && a_img.dtype() == mx::bfloat16 &&
        is_h3_mod_vec(a_txt, x.shape(1)) &&
        is_h3_mod_vec(a_img, x.shape(1))) {
        g_h3_gated_residual_hits.fetch_add(1, std::memory_order_relaxed);
        const int n = x.shape(0);
        const int d = x.shape(1);
        const int cols4 = d / 4;
        static const auto kernel = vf::metal_kernel(
            "vf_h3_gated_residual_dual",
            {"x", "delta", "a_txt", "a_img", "n_txt"},
            {"out"},
            kH3GatedResidualDualSrc,
            "",
            true,
            false);
        return kernel(
            {x, delta, a_txt, a_img, Array(n_txt, mx::int32)},
            {x.shape()},
            {mx::bfloat16},
            {cols4, n, 1},
            {64, 1, 1},
            {{"D", d}},
            std::nullopt,
            false,
            {})[0];
    }
    return stock_h3_gated_residual_dual(x, delta, a_txt, a_img, n_txt);
}

std::pair<Array, Array> h3_gated_residual_rms_adaln_dual(
    const Array& x, const Array& delta,
    const Array& a_txt, const Array& a_img,
    const Array& norm_w,
    const Array& g_txt, const Array& b_txt,
    const Array& g_img, const Array& b_img,
    int n_txt, float eps) {
    const bool d_ok = x.ndim() == 2 &&
                      (x.shape(1) >= 4096 ? (x.shape(1) % 4 == 0)
                                          : (x.shape(1) >= 128 && x.shape(1) % 128 == 0));
    const bool shape_ok = d_ok && delta.ndim() == 2 && x.shape() == delta.shape() &&
                          x.shape(0) > 0 && n_txt >= 0 && n_txt <= x.shape(0) &&
                          x.dtype() == mx::bfloat16 && delta.dtype() == mx::bfloat16 &&
                          a_txt.dtype() == mx::bfloat16 && a_img.dtype() == mx::bfloat16 &&
                          norm_w.dtype() == mx::bfloat16 &&
                          g_txt.dtype() == mx::bfloat16 && b_txt.dtype() == mx::bfloat16 &&
                          g_img.dtype() == mx::bfloat16 && b_img.dtype() == mx::bfloat16 &&
                          norm_w.ndim() == 1 && norm_w.shape(0) == x.shape(1) &&
                          is_h3_mod_vec(a_txt, x.shape(1)) && is_h3_mod_vec(a_img, x.shape(1)) &&
                          is_h3_mod_vec(g_txt, x.shape(1)) && is_h3_mod_vec(b_txt, x.shape(1)) &&
                          is_h3_mod_vec(g_img, x.shape(1)) && is_h3_mod_vec(b_img, x.shape(1)) &&
                          is_known_row_contiguous(x) && is_known_row_contiguous(delta) &&
                          is_known_row_contiguous(a_txt) && is_known_row_contiguous(a_img) &&
                          is_known_row_contiguous(norm_w) &&
                          is_known_row_contiguous(g_txt) && is_known_row_contiguous(b_txt) &&
                          is_known_row_contiguous(g_img) && is_known_row_contiguous(b_img) &&
                          mx::default_device() == mx::Device::gpu;
    if (shape_ok && h3_dit_fused_enabled() && h3_rms_adaln_wide_qualified(x.shape(1))) {
        g_h3_gated_residual_rms_adaln_hits.fetch_add(1, std::memory_order_relaxed);
        const int rows = x.shape(0);
        const int d = x.shape(1);
        const int tg_size = (d >= 4096) ? 1024 : (d / 4);
        const int sg_count = tg_size / 32;
        const int max_iters = ((d / 4) + tg_size - 1) / tg_size;
        static const auto kernel = vf::metal_kernel(
            "vf_h3_gated_residual_rms_adaln_dual",
            {"x", "delta", "a_txt", "a_img", "norm_w", "g_txt", "b_txt", "g_img", "b_img", "n_txt", "eps"},
            {"x_out", "h_out"},
            kH3GatedResidualRmsAdalnDualSrc,
            "",
            true);
        auto outs = kernel(
            {x, delta, a_txt, a_img, norm_w, g_txt, b_txt, g_img, b_img,
             Array(n_txt, mx::int32), Array(eps, mx::float32)},
            {x.shape(), x.shape()},
            {mx::bfloat16, mx::bfloat16},
            {tg_size, rows, 1},
            {tg_size, 1, 1},
            {{"D", d}, {"TG_SIZE", tg_size}, {"SG_COUNT", sg_count}, {"MAX_ITERS", max_iters}},
            std::nullopt,
            false,
            {});
        return {std::move(outs[0]), std::move(outs[1])};
    }
    auto x_new = h3_gated_residual_dual(x, delta, a_txt, a_img, n_txt);
    auto h_new = h3_rms_adaln_dual(x_new, norm_w, g_txt, b_txt, g_img, b_img, n_txt, eps);
    return {std::move(x_new), std::move(h_new)};
}

std::pair<Array, Array> h3_qk_norm_partial_rope_pack_pair(
    const Array& q, const Array& k,
    const Array& q_norm_w, const Array& k_norm_w,
    const Array& cos_t, const Array& sin_t, float eps) {
    const bool shape_ok =
        q.ndim() == 3 && k.ndim() == 3 && q.shape() == k.shape() &&
        q.shape(0) > 0 && q.shape(1) > 0 && q.shape(2) == 128 &&
        q.size() > 0 && k.size() > 0 &&
        static_cast<int64_t>(q.shape(1)) * 2LL <=
            static_cast<int64_t>(std::numeric_limits<int>::max()) &&
        q_norm_w.ndim() == 1 && q_norm_w.shape(0) == 128 &&
        k_norm_w.ndim() == 1 && k_norm_w.shape(0) == 128 &&
        cos_t.ndim() == 3 && cos_t.shape(0) == q.shape(0) &&
        cos_t.shape(1) == 1 && cos_t.shape(2) == 48 &&
        sin_t.ndim() == 3 && sin_t.shape(0) == q.shape(0) &&
        sin_t.shape(1) == 1 && sin_t.shape(2) == 48;
    const bool dtype_ok =
        q.dtype() == mx::bfloat16 && k.dtype() == mx::bfloat16 &&
        q_norm_w.dtype() == mx::bfloat16 && k_norm_w.dtype() == mx::bfloat16 &&
        cos_t.dtype() == mx::float32 && sin_t.dtype() == mx::float32;
    if (h3_dit_fused_enabled() && mx::default_device() == mx::Device::gpu &&
        shape_ok && dtype_ok &&
        is_known_row_contiguous(q) && is_known_row_contiguous(k) &&
        is_known_row_contiguous(q_norm_w) && is_known_row_contiguous(k_norm_w) &&
        is_known_row_contiguous(cos_t) && is_known_row_contiguous(sin_t)) {
        const int n = q.shape(0);
        const int h = q.shape(1);
        const int grid_y = static_cast<int>(static_cast<int64_t>(h) * 2LL);
        static const auto kernel = vf::metal_kernel(
            "vf_h3_qk_norm_partial_rope_pack_pair",
            {"q_in", "k_in", "q_norm_w", "k_norm_w", "cos_t", "sin_t", "eps"},
            {"q_out", "k_out"},
            kH3QkNormPartialRopePackPairSrc,
            "",
            true,
            false);
        auto outs = kernel(
            {q, k, q_norm_w, k_norm_w, cos_t, sin_t, Array(eps, mx::float32)},
            {{1, h, n, 128}, {1, h, n, 128}},
            {mx::bfloat16, mx::bfloat16},
            {32, grid_y, n},
            {32, 1, 1},
            {},
            std::nullopt,
            false,
            {});
        g_h3_qk_norm_partial_rope_pair_hits.fetch_add(1, std::memory_order_relaxed);
        return {std::move(outs[0]), std::move(outs[1])};
    }
    return {stock_h3_qk_norm_partial_rope_pack(q, q_norm_w, cos_t, sin_t, eps),
            stock_h3_qk_norm_partial_rope_pack(k, k_norm_w, cos_t, sin_t, eps)};
}

Array h3_packed_swiglu(const Array& uv, int ffn_size) {
    if (uv.ndim() != 2 || uv.shape(0) <= 0 || ffn_size <= 0 ||
        static_cast<int64_t>(uv.shape(1)) != 2LL * static_cast<int64_t>(ffn_size)) {
        throw std::invalid_argument("Invalid H3 packed SwiGLU input shape or ffn_size");
    }
    const int rows = uv.shape(0);
    const int two_ffn = static_cast<int>(2LL * static_cast<int64_t>(ffn_size));
    const auto value = mx::slice(uv, {0, 0}, {rows, ffn_size});
    const auto gate = mx::slice(uv, {0, ffn_size}, {rows, two_ffn});
    if (h3_dit_fused_enabled() && mx::default_device() == mx::Device::gpu &&
        uv.dtype() == mx::bfloat16) {
        g_h3_packed_swiglu_hits.fetch_add(1, std::memory_order_relaxed);
        static const auto compiled = mx::compile([](const std::vector<Array>& inputs) {
            return std::vector<Array>{inputs[0] * (inputs[1] * mx::sigmoid(inputs[1]))};
        }, true);
        return compiled({value, gate})[0];
    }
    return value * silu(gate);
}

Array h3_packed_swiglu_gate_first(const Array& uv, int ffn_size) {
    if (uv.ndim() != 2 || uv.shape(0) <= 0 || ffn_size <= 0 ||
        static_cast<int64_t>(uv.shape(1)) != 2LL * static_cast<int64_t>(ffn_size)) {
        throw std::invalid_argument("Invalid H3 packed SwiGLU input shape or ffn_size");
    }
    const int rows = uv.shape(0);
    const int two_ffn = static_cast<int>(2LL * static_cast<int64_t>(ffn_size));
    const auto gate = mx::slice(uv, {0, 0}, {rows, ffn_size});
    const auto up = mx::slice(uv, {0, ffn_size}, {rows, two_ffn});
    if (h3_dit_fused_enabled() && mx::default_device() == mx::Device::gpu &&
        uv.dtype() == mx::bfloat16) {
        g_h3_packed_swiglu_hits.fetch_add(1, std::memory_order_relaxed);
        static const auto compiled = mx::compile([](const std::vector<Array>& inputs) {
            return std::vector<Array>{inputs[0] * (inputs[1] * mx::sigmoid(inputs[1]))};
        }, true);
        return compiled({up, gate})[0];
    }
    return up * silu(gate);
}

int H3AdalnTable::find_timestep(float t) const {
    for (size_t i = 0; i < timesteps.size(); ++i) {
        if (std::fabs(timesteps[i] - t) <= 1e-6f) {
            return static_cast<int>(i);
        }
    }
    throw std::runtime_error("Timestep not found in precomputed H3AdalnTable");
}

bool h3_adaln_cache_enabled() noexcept {
    // Set VESPERFORGE_H3_ADALN_CACHE=0 to disable in-memory and on-disk AdaLN
    // table caching for A/B runs.
    const char* v = std::getenv("VESPERFORGE_H3_ADALN_CACHE");
    return !(v && v[0] == '0' && v[1] == '\0');
}

H3AdalnCacheStats h3_adaln_cache_stats() noexcept {
    return H3AdalnCacheStats{
        .memory_hits = g_adaln_memory_hits.load(std::memory_order_relaxed),
        .disk_hits = g_adaln_disk_hits.load(std::memory_order_relaxed),
        .misses = g_adaln_misses.load(std::memory_order_relaxed),
        .disk_writes = g_adaln_disk_writes.load(std::memory_order_relaxed),
        .disk_rejects = g_adaln_disk_rejects.load(std::memory_order_relaxed),
        .adaln_tensors_loaded = g_adaln_tensors_loaded.load(std::memory_order_relaxed),
        .adaln_tensors_skipped = g_adaln_tensors_skipped.load(std::memory_order_relaxed),
        .adaln_bytes_loaded = g_adaln_bytes_loaded.load(std::memory_order_relaxed),
        .adaln_bytes_skipped = g_adaln_bytes_skipped.load(std::memory_order_relaxed),
    };
}

void reset_h3_adaln_cache_stats() noexcept {
    g_adaln_memory_hits.store(0, std::memory_order_relaxed);
    g_adaln_disk_hits.store(0, std::memory_order_relaxed);
    g_adaln_misses.store(0, std::memory_order_relaxed);
    g_adaln_disk_writes.store(0, std::memory_order_relaxed);
    g_adaln_disk_rejects.store(0, std::memory_order_relaxed);
    g_adaln_tensors_loaded.store(0, std::memory_order_relaxed);
    g_adaln_tensors_skipped.store(0, std::memory_order_relaxed);
    g_adaln_bytes_loaded.store(0, std::memory_order_relaxed);
    g_adaln_bytes_skipped.store(0, std::memory_order_relaxed);
}

void clear_h3_adaln_memory_cache() noexcept {
    std::lock_guard<std::mutex> lock(g_adaln_cache_mutex);
    g_adaln_memory_cache.clear();
}

H3AdalnCacheKey make_h3_adaln_cache_key(
    const std::array<uint8_t, 32>& weight_digest,
    const std::vector<float>& unique_timesteps,
    const H3DitConfig& cfg) {
    H3AdalnCacheKey key;
    key.weight_digest = weight_digest;
    key.timestep_bits.reserve(unique_timesteps.size());
    for (float t : unique_timesteps) {
        key.timestep_bits.push_back(std::bit_cast<uint32_t>(t));
    }
    key.num_layers = cfg.num_layers;
    key.hidden_size = cfg.hidden_size;
    key.time_freq_dim = cfg.time_freq_dim;
    key.time_hidden_dim = cfg.time_hidden_dim;
    key.time_embed_dim = cfg.time_embed_dim;
    return key;
}

std::filesystem::path h3_adaln_cache_file_path(
    const std::filesystem::path& cache_dir,
    const H3AdalnCacheKey& key) {
    std::vector<uint8_t> header;
    if (!encode_adaln_cache_header(key, header)) {
        return {};
    }
    uint8_t digest[CC_SHA256_DIGEST_LENGTH]{};
    CC_SHA256_CTX ctx{};
    CC_SHA256_Init(&ctx);
    sha256_update_bytes(&ctx, header.data(), header.size());
    CC_SHA256_Final(digest, &ctx);

    static constexpr char kHex[] = "0123456789abcdef";
    std::string name = "adaln-v1-";
    name.reserve(name.size() + CC_SHA256_DIGEST_LENGTH * 2 + 4);
    for (uint8_t b : digest) {
        name.push_back(kHex[b >> 4]);
        name.push_back(kHex[b & 0x0fu]);
    }
    name += ".bin";
    return cache_dir / name;
}

std::optional<H3AdalnTable> try_load_h3_adaln_cached(
    const H3AdalnCacheKey& key,
    const std::filesystem::path& cache_dir) {
    if (!h3_adaln_cache_enabled()) {
        return std::nullopt;
    }
    std::vector<uint8_t> expected_header;
    size_t block_elems = 0;
    size_t norm_elems = 0;
    size_t payload_bytes = 0;
    if (!encode_adaln_cache_header(key, expected_header) ||
        !compute_adaln_payload_sizes(key, block_elems, norm_elems, payload_bytes)) {
        return std::nullopt;
    }

    {
        std::vector<uint16_t> host_copy;
        bool found = false;
        {
            std::lock_guard<std::mutex> lock(g_adaln_cache_mutex);
            for (auto it = g_adaln_memory_cache.begin(); it != g_adaln_memory_cache.end(); ++it) {
                if (it->first == key &&
                    it->second.data.size() == payload_bytes / sizeof(uint16_t)) {
                    host_copy = it->second.data;
                    if (std::next(it) != g_adaln_memory_cache.end()) {
                        auto entry = std::move(*it);
                        g_adaln_memory_cache.erase(it);
                        g_adaln_memory_cache.push_back(std::move(entry));
                    }
                    found = true;
                    break;
                }
            }
        }
        if (found) {
            H3AdalnTable table = materialize_adaln_table_from_host(key, host_copy, block_elems);
            g_adaln_memory_hits.fetch_add(1, std::memory_order_relaxed);
            return table;
        }
    }

    if (!cache_dir.empty()) {
        const auto path = h3_adaln_cache_file_path(cache_dir, key);
        if (!path.empty()) {
            const uint64_t overhead =
                static_cast<uint64_t>(expected_header.size()) +
                static_cast<uint64_t>(CC_SHA256_DIGEST_LENGTH);
            if (static_cast<uint64_t>(payload_bytes) >
                std::numeric_limits<uint64_t>::max() - overhead) {
                return std::nullopt;
            }
            const uint64_t expected_size = overhead + static_cast<uint64_t>(payload_bytes);

            ScopedFd file(::open(path.c_str(), O_RDONLY | O_NOFOLLOW));
            if (file.fd < 0) {
                if (errno == ENOENT) {
                    g_adaln_misses.fetch_add(1, std::memory_order_relaxed);
                    return std::nullopt;
                }
                g_adaln_disk_rejects.fetch_add(1, std::memory_order_relaxed);
                return std::nullopt;
            }

            struct stat st{};
            if (::fstat(file.fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
                static_cast<uint64_t>(st.st_size) != expected_size) {
                g_adaln_disk_rejects.fetch_add(1, std::memory_order_relaxed);
                return std::nullopt;
            }

            std::vector<uint8_t> header_buf(expected_header.size());
            if (!read_all_fd(file.fd, header_buf.data(), header_buf.size()) ||
                std::memcmp(header_buf.data(), expected_header.data(), header_buf.size()) != 0 ||
                read_le_u32(header_buf.data() + 8) != kH3AdalnCacheVersion ||
                read_le_u32(header_buf.data() + 12) != static_cast<uint32_t>(key.num_layers) ||
                read_le_u32(header_buf.data() + 16) != static_cast<uint32_t>(key.hidden_size)) {
                g_adaln_disk_rejects.fetch_add(1, std::memory_order_relaxed);
                return std::nullopt;
            }

            std::vector<uint16_t> payload_buf(payload_bytes / sizeof(uint16_t));
            if (!read_all_fd(file.fd, reinterpret_cast<uint8_t*>(payload_buf.data()), payload_bytes)) {
                g_adaln_disk_rejects.fetch_add(1, std::memory_order_relaxed);
                return std::nullopt;
            }

            uint8_t stored_digest[CC_SHA256_DIGEST_LENGTH]{};
            if (!read_all_fd(file.fd, stored_digest, CC_SHA256_DIGEST_LENGTH)) {
                g_adaln_disk_rejects.fetch_add(1, std::memory_order_relaxed);
                return std::nullopt;
            }

            uint8_t actual_digest[CC_SHA256_DIGEST_LENGTH]{};
            CC_SHA256_CTX ctx{};
            CC_SHA256_Init(&ctx);
            sha256_update_bytes(&ctx, header_buf.data(), header_buf.size());
            sha256_update_bytes(&ctx, payload_buf.data(), payload_bytes);
            CC_SHA256_Final(actual_digest, &ctx);
            if (std::memcmp(actual_digest, stored_digest, CC_SHA256_DIGEST_LENGTH) != 0) {
                g_adaln_disk_rejects.fetch_add(1, std::memory_order_relaxed);
                return std::nullopt;
            }

            H3AdalnTable table = materialize_adaln_table_from_host(key, payload_buf, block_elems);
            {
                std::lock_guard<std::mutex> lock(g_adaln_cache_mutex);
                insert_adaln_memory_cache_locked(key, H3AdalnHostPayload{std::move(payload_buf)});
            }
            g_adaln_disk_hits.fetch_add(1, std::memory_order_relaxed);
            return table;
        }
    }

    g_adaln_misses.fetch_add(1, std::memory_order_relaxed);
    return std::nullopt;
}

bool store_h3_adaln_cached(
    const H3AdalnCacheKey& key,
    const H3AdalnTable& table,
    const std::filesystem::path& cache_dir) {
    if (!h3_adaln_cache_enabled()) {
        return false;
    }
    std::vector<uint8_t> header;
    size_t block_elems = 0;
    size_t norm_elems = 0;
    size_t payload_bytes = 0;
    if (!encode_adaln_cache_header(key, header) ||
        !compute_adaln_payload_sizes(key, block_elems, norm_elems, payload_bytes)) {
        return false;
    }
    const int u = static_cast<int>(key.timestep_bits.size());
    if (table.timesteps.size() != key.timestep_bits.size() ||
        table.blocks.size() != static_cast<size_t>(key.num_layers)) {
        return false;
    }
    for (size_t i = 0; i < key.timestep_bits.size(); ++i) {
        if (std::bit_cast<uint32_t>(table.timesteps[i]) != key.timestep_bits[i]) {
            return false;
        }
    }
    const mx::Shape expected_block{u, 3, 6, key.hidden_size};
    const mx::Shape expected_norm{u, 2, key.hidden_size};
    for (const auto& b : table.blocks) {
        if (b.dtype() != mx::bfloat16 || b.shape() != expected_block) {
            return false;
        }
    }
    if (table.norm_out.dtype() != mx::bfloat16 || table.norm_out.shape() != expected_norm) {
        return false;
    }

    std::vector<uint16_t> host_payload(payload_bytes / sizeof(uint16_t));
    {
        std::vector<Array> raw_blocks;
        raw_blocks.reserve(table.blocks.size());
        std::vector<Array> to_eval;
        to_eval.reserve(table.blocks.size() + 1);
        for (const auto& b : table.blocks) {
            Array c = mx::contiguous(mx::view(b, mx::uint16));
            to_eval.push_back(c);
            raw_blocks.push_back(std::move(c));
        }
        Array raw_norm = mx::contiguous(mx::view(table.norm_out, mx::uint16));
        to_eval.push_back(raw_norm);
        mx::eval(to_eval);
        mx::synchronize();

        uint16_t* dst = host_payload.data();
        for (const auto& rb : raw_blocks) {
            std::memcpy(dst, rb.data<uint16_t>(), block_elems * sizeof(uint16_t));
            dst += block_elems;
        }
        std::memcpy(dst, raw_norm.data<uint16_t>(), norm_elems * sizeof(uint16_t));
    }

    bool disk_ok = true;
    if (!cache_dir.empty()) {
        disk_ok = false;
        const auto final_path = h3_adaln_cache_file_path(cache_dir, key);
        std::error_code ec;
        if (!final_path.empty()) {
            std::filesystem::create_directories(cache_dir, ec);
            if (!ec) {
                const pid_t pid = ::getpid();
                std::filesystem::path tmp_path;
                int fd = -1;
                for (int attempt = 0; attempt < 8; ++attempt) {
                    const uint64_t seq = g_adaln_tmp_seq.fetch_add(1, std::memory_order_relaxed);
                    tmp_path = cache_dir / (".adaln-v1-" + std::to_string(pid) + "-" + std::to_string(seq) + ".tmp");
                    fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
                    if (fd >= 0) {
                        break;
                    }
                    if (errno != EEXIST) {
                        break;
                    }
                }
                if (fd >= 0) {
                    CC_SHA256_CTX ctx{};
                    CC_SHA256_Init(&ctx);
                    sha256_update_bytes(&ctx, header.data(), header.size());
                    sha256_update_bytes(&ctx, host_payload.data(), payload_bytes);
                    uint8_t digest[CC_SHA256_DIGEST_LENGTH]{};
                    CC_SHA256_Final(digest, &ctx);

                    bool ok = write_all_fd(fd, header.data(), header.size()) &&
                              write_all_fd(fd, reinterpret_cast<const uint8_t*>(host_payload.data()), payload_bytes) &&
                              write_all_fd(fd, digest, CC_SHA256_DIGEST_LENGTH);
                    if (::close(fd) != 0) {
                        ok = false;
                    }
                    if (ok) {
                        std::filesystem::rename(tmp_path, final_path, ec);
                        if (!ec) {
                            g_adaln_disk_writes.fetch_add(1, std::memory_order_relaxed);
                            disk_ok = true;
                        } else {
                            ::unlink(tmp_path.c_str());
                        }
                    } else {
                        ::unlink(tmp_path.c_str());
                    }
                }
            }
        }
    }

    {
        std::lock_guard<std::mutex> lock(g_adaln_cache_mutex);
        insert_adaln_memory_cache_locked(key, H3AdalnHostPayload{std::move(host_payload)});
    }
    return disk_ok;
}

Weights load_h3_dit_weights(const std::filesystem::path& path, bool include_adaln,
                            int num_layers, bool finalize_nvfp4) {
    Weights weights;
    for (const auto& shard : collect_shards(path)) {
        const int fd = ::open(shard.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            throw std::runtime_error("Cannot open H3 DiT weight shard: " + shard.string());
        }
        std::shared_ptr<vf::PinnedFdReader> reader;
        try {
            reader = std::make_shared<vf::PinnedFdReader>(fd, shard.string(), /*force_nocache=*/true);
        } catch (...) {
            ::close(fd);
            throw;
        }
        ::close(fd);
        auto [tensors, metadata] = mx::load_safetensors(reader, mx::Device::cpu);
        (void)metadata;
        for (auto& [name, tensor] : tensors) {
            if (name.ends_with(".input_scale") || name.ends_with(".comfy_attention.config")) {
                continue;
            }
            if (is_h3_adaln_weight_name(name, num_layers)) {
                const uint64_t nbytes = static_cast<uint64_t>(tensor.nbytes());
                if (!include_adaln) {
                    g_adaln_tensors_skipped.fetch_add(1, std::memory_order_relaxed);
                    g_adaln_bytes_skipped.fetch_add(nbytes, std::memory_order_relaxed);
                    continue;
                }
                g_adaln_tensors_loaded.fetch_add(1, std::memory_order_relaxed);
                g_adaln_bytes_loaded.fetch_add(nbytes, std::memory_order_relaxed);
            }
            // Keep BF16, FP32, and quantized weights verbatim without FP32 precasting.
            weights.tensors.emplace(name, std::move(tensor));
        }
    }
    vf::image_proj::prepare_convrot_weights(weights);
    vf::image_proj::prepare_fp4_weights(weights);
    if (finalize_nvfp4 && vf::image_proj::finalize_nvfp4_weights(weights) > 0) {
        mx::synchronize();
        mx::clear_cache();
    }
    return weights;
}

namespace {

bool parse_nonneg_int(const char* text, int& out) {
    if (!text || text[0] == '\0') {
        return false;
    }
    int value = 0;
    for (const char* p = text; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            return false;
        }
        const int digit = *p - '0';
        if (value > (std::numeric_limits<int>::max() - digit) / 10) {
            return false;
        }
        value = value * 10 + digit;
    }
    out = value;
    return true;
}

Array fresh_load(const Array& source) {
    return Array(source.shape(), source.dtype(), source.primitive_ptr(), source.inputs());
}

bool is_unevaluated_load(const Array& a) {
    return a.has_primitive() && !a.is_available() && a.inputs().empty() &&
        std::string_view(a.primitive().name()) == "Load";
}

bool is_streamable_h3_block_weight(std::string_view key, const Array& tensor,
                                   std::string_view prefix) {
    return key.starts_with(prefix) && key.ends_with(".weight") &&
           !key.ends_with(".adaln_proj.linear.weight") &&
           tensor.ndim() == 2 && is_unevaluated_load(tensor);
}

void async_eval_weights(const Weights& w) {
    std::vector<Array> pending;
    pending.reserve(w.tensors.size());
    for (const auto& [key, value] : w.tensors) {
        if (!value.is_available()) {
            pending.push_back(value);
        }
    }
    if (!pending.empty()) {
        vf::async_eval(std::move(pending));
    }
}

} // namespace

size_t h3_dit_activation_bytes(int seq_rows, const H3DitConfig& cfg) {
    const size_t rows = static_cast<size_t>(std::max(seq_rows, 0));
    const size_t hidden = static_cast<size_t>(cfg.hidden_size) * 10u * 2u;
    const size_t ffn = static_cast<size_t>(cfg.ffn_size) * 3u * 2u;
    return rows * (hidden + ffn) + (512ULL << 20);
}

size_t h3_dit_resident_budget_bytes(size_t working_set) {
    if (working_set == 0) {
        return 0;
    }
    constexpr size_t kGiB = 1024ULL * 1024ULL * 1024ULL;
    constexpr size_t kWs10 = 10ULL * kGiB;
    constexpr size_t kWs12 = 12ULL * kGiB;
    constexpr size_t kWs16 = 16ULL * kGiB;
    constexpr size_t kWs21 = 21ULL * kGiB;

    constexpr size_t kBudget10 = (kWs10 / 100u) * 75u;
    constexpr size_t kBudget12 = (kWs12 / 10u) * 7u;
    constexpr size_t kBudget16 = (kWs16 / 4u) * 3u;
    constexpr size_t kBudget21 = (kWs21 / 100u) * 88u;

    if (working_set <= kWs10) {
        return (working_set / 100u) * 75u;
    }
    if (working_set <= kWs12) {
        return kBudget10 + ((working_set - kWs10) * (kBudget12 - kBudget10)) / (kWs12 - kWs10);
    }
    if (working_set <= kWs16) {
        return kBudget12 + ((working_set - kWs12) * (kBudget16 - kBudget12)) / (kWs16 - kWs12);
    }
    if (working_set < kWs21) {
        const size_t dx = working_set - kWs16;
        const size_t span = kWs21 - kWs16;
        const size_t dy = kBudget21 - kBudget16;
        return kBudget16 + static_cast<size_t>(
            (static_cast<double>(dx) * static_cast<double>(dy)) / static_cast<double>(span));
    }
    return (working_set / 100u) * 88u;
}

int h3_dit_resident_layers(const Weights& w, const H3DitConfig& cfg,
                           size_t activation_bytes, size_t budget_bytes) {
    const bool comfy = is_comfy_h3_dit(w);
    size_t total = 0;
    for (const auto& [key, value] : w.tensors) {
        total += value.nbytes();
    }
    std::vector<size_t> streamable(static_cast<size_t>(cfg.num_layers), 0);
    bool any_streamable = false;
    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string prefix = block_prefix(i, comfy) + ".";
        for (const auto& [key, value] : w.tensors) {
            if (is_streamable_h3_block_weight(key, value, prefix)) {
                streamable[static_cast<size_t>(i)] += value.nbytes();
                any_streamable = true;
            }
        }
    }
    if (!any_streamable || total + activation_bytes <= budget_bytes) {
        return cfg.num_layers;
    }
    size_t resident = total;
    for (int r = cfg.num_layers - 1; r >= 0; --r) {
        resident -= streamable[static_cast<size_t>(r)];
        size_t window = streamable[static_cast<size_t>(r)];
        for (int i = r; i + 1 < cfg.num_layers; ++i) {
            window = std::max(window,
                              streamable[static_cast<size_t>(i)] + streamable[static_cast<size_t>(i + 1)]);
        }
        if (resident + window + activation_bytes <= budget_bytes) {
            return r;
        }
    }
    return 0;
}

int resolve_h3_resident_layers(const Weights& w, const H3DitConfig& cfg,
                               size_t activation_bytes) {
    // Set VESPERFORGE_H3_RESIDENT_LAYERS=0..num_layers for A/B runs.
    if (const char* forced = std::getenv("VESPERFORGE_H3_RESIDENT_LAYERS"); forced && forced[0] != '\0') {
        int value = -1;
        if (std::strlen(forced) > 6 || !parse_nonneg_int(forced, value) || value > cfg.num_layers) {
            throw std::runtime_error("VESPERFORGE_H3_RESIDENT_LAYERS must be an integer from 0 to the block count");
        }
        return value;
    }
    const size_t working_set = static_cast<size_t>(vf::gpu_working_set_bytes());
    if (working_set == 0) {
        return cfg.num_layers;
    }
    const size_t budget = h3_dit_resident_budget_bytes(working_set);
    return h3_dit_resident_layers(w, cfg, activation_bytes, budget);
}

H3DitLayerStream split_h3_streamed_layers(Weights& w, const H3DitConfig& cfg,
                                          int resident_layers) {
    if (resident_layers < 0 || resident_layers > cfg.num_layers) {
        throw std::runtime_error("H3 resident DiT layer count out of range");
    }
    H3DitLayerStream stream;
    stream.resident_layers = resident_layers;
    stream.comfy = is_comfy_h3_dit(w);
    stream.sources.resize(static_cast<size_t>(cfg.num_layers));
    for (int i = resident_layers; i < cfg.num_layers; ++i) {
        const std::string prefix = block_prefix(i, stream.comfy) + ".";
        auto& sources = stream.sources[static_cast<size_t>(i)];
        for (auto it = w.tensors.begin(); it != w.tensors.end();) {
            if (is_streamable_h3_block_weight(it->first, it->second, prefix)) {
                sources.emplace_back(it->first, std::move(it->second));
                it = w.tensors.erase(it);
            } else {
                ++it;
            }
        }
    }
    return stream;
}

Weights materialize_h3_streamed_block(const Weights& w, const H3DitLayerStream& stream,
                                      int layer) {
    const std::string prefix = block_prefix(layer, stream.comfy) + ".";
    Weights lw;
    auto copy_prefix = [&](auto& dst, const auto& src) {
        for (const auto& [key, value] : src) {
            if (key.starts_with(prefix)) {
                dst.emplace(key, value);
            }
        }
    };
    copy_prefix(lw.tensors, w.tensors);
    copy_prefix(lw.validated_convrot_prefixes, w.validated_convrot_prefixes);
    copy_prefix(lw.validated_fp8_prefixes, w.validated_fp8_prefixes);
    copy_prefix(lw.validated_fp8_scales, w.validated_fp8_scales);
    copy_prefix(lw.validated_fp4_prefixes, w.validated_fp4_prefixes);
    copy_prefix(lw.validated_fp4_scales, w.validated_fp4_scales);
    copy_prefix(lw.unswizzled_nvfp4_scales, w.unswizzled_nvfp4_scales);
    copy_prefix(lw.validated_nvfp4_scale2, w.validated_nvfp4_scale2);
    copy_prefix(lw.validated_nvfp4_pre_quant_scales, w.validated_nvfp4_pre_quant_scales);
    copy_prefix(lw.swapped_nvfp4_weights, w.swapped_nvfp4_weights);
    for (const auto& [key, source] : stream.sources[static_cast<size_t>(layer)]) {
        Array loaded = fresh_load(source);
        if (key.ends_with(".weight")) {
            const std::string stem = key.substr(0, key.size() - 7);
            if (lw.has(stem + ".weight_scale_2")) {
                loaded = vf::image_proj::swap_nvfp4_nibbles(loaded);
                lw.swapped_nvfp4_weights.insert_or_assign(stem, loaded.id());
            }
        }
        lw.tensors.emplace(key, std::move(loaded));
    }
    return lw;
}

Array h3_timestep_sinusoidal(const std::vector<float>& timesteps, int freq_dim) {
    if (timesteps.empty() || freq_dim <= 0 || freq_dim % 2 != 0) {
        throw std::runtime_error("Invalid timesteps or time_freq_dim");
    }
    const int half = freq_dim / 2;
    const int u = static_cast<int>(timesteps.size());
    std::vector<float> out(static_cast<size_t>(u * freq_dim));
    for (int i = 0; i < u; ++i) {
        const double t = static_cast<double>(timesteps[static_cast<size_t>(i)]);
        for (int k = 0; k < half; ++k) {
            const double omega = std::pow(10000.0, -static_cast<double>(k) / static_cast<double>(half));
            const double angle = t * omega;
            // cos first, sin second (flip_sin_to_cos=True, downscale_freq_shift=0).
            out[static_cast<size_t>(i * freq_dim + k)] = static_cast<float>(std::cos(angle));
            out[static_cast<size_t>(i * freq_dim + half + k)] = static_cast<float>(std::sin(angle));
        }
    }
    return Array(out.data(), {u, freq_dim}, mx::float32);
}

Array h3_time_embed(const Weights& w, const std::vector<float>& timesteps, const H3DitConfig& cfg) {
    const auto sinu = h3_timestep_sinusoidal(timesteps, cfg.time_freq_dim);
    const auto h = silu(linear_bias_fp32(w, sinu, "time_embedder.linear_1"));
    return linear_bias_fp32(w, h, "time_embedder.linear_2");
}

bool is_comfy_h3_dit_weights(const Weights& w) noexcept {
    return is_comfy_h3_dit(w);
}

std::string h3_block_prefix(int index, bool comfy) {
    return block_prefix(index, comfy);
}

H3AdalnBuilder begin_h3_adaln(Weights& w, const std::vector<float>& unique_timesteps,
                              const H3DitConfig& cfg, bool unload_projections) {
    H3AdalnBuilder builder;
    builder.table.timesteps = unique_timesteps;
    builder.cfg = cfg;
    builder.has_rank8 = w.has("adaln_t_table");
    builder.comfy = is_comfy_h3_dit(w);
    builder.unload_projections = unload_projections;
    // Comfy pruned adaln_t_table already stores post-SiLU Rank-8 basis coordinates.
    builder.adaln_in = builder.has_rank8
        ? mx::astype(h3_rank8_time_embed(w, unique_timesteps), mx::bfloat16)
        : mx::astype(silu(h3_time_embed(w, unique_timesteps, cfg)), mx::bfloat16);
    mx::eval(builder.adaln_in);
    builder.table.blocks.reserve(static_cast<size_t>(cfg.num_layers));
    return builder;
}

bool precompute_h3_adaln_step(H3AdalnBuilder& builder, Weights& w, int max_layers) {
    if (builder.finished) {
        return true;
    }
    const int u = static_cast<int>(builder.table.timesteps.size());
    const int budget = std::max(1, max_layers);
    const int end = std::min(builder.next_layer + budget, builder.cfg.num_layers);
    for (int i = builder.next_layer; i < end; ++i) {
        const std::string prefix = block_prefix(i, builder.comfy) + ".adaln_proj.linear";
        auto mod = linear_with_optional_bias(w, builder.adaln_in, prefix);
        if (mod.dtype() != mx::bfloat16) {
            mod = mx::astype(mod, mx::bfloat16);
        }
        mod = mx::reshape(mod, {u, 3, 6, builder.cfg.hidden_size});
        mx::eval(mod);
        builder.table.blocks.push_back(std::move(mod));
        if (builder.unload_projections) {
            w.tensors.erase(prefix + ".weight");
            w.tensors.erase(prefix + ".bias");
        }
    }
    builder.next_layer = end;
    if (builder.next_layer < builder.cfg.num_layers) {
        if (builder.unload_projections) {
            mx::synchronize();
            mx::clear_cache();
        }
        return false;
    }

    const std::string norm_out_prefix =
        builder.comfy ? "final_layer.adaln_proj.linear" : "norm_out.linear";
    auto norm_mod = linear_with_optional_bias(w, builder.adaln_in, norm_out_prefix);
    if (norm_mod.dtype() != mx::bfloat16) {
        norm_mod = mx::astype(norm_mod, mx::bfloat16);
    }
    norm_mod = mx::reshape(norm_mod, {u, 2, builder.cfg.hidden_size});
    mx::eval(norm_mod);
    builder.table.norm_out = std::move(norm_mod);
    if (builder.unload_projections) {
        w.tensors.erase(norm_out_prefix + ".weight");
        w.tensors.erase(norm_out_prefix + ".bias");
        if (builder.has_rank8) {
            w.tensors.erase("adaln_t_table");
        } else {
            w.tensors.erase("time_embedder.linear_1.weight");
            w.tensors.erase("time_embedder.linear_1.bias");
            w.tensors.erase("time_embedder.linear_2.weight");
            w.tensors.erase("time_embedder.linear_2.bias");
        }
        mx::synchronize();
        mx::clear_cache();
    }
    builder.finished = true;
    return true;
}

H3AdalnTable precompute_h3_adaln(Weights& w, const std::vector<float>& unique_timesteps,
                                 const H3DitConfig& cfg, bool unload_projections) {
    auto builder = begin_h3_adaln(w, unique_timesteps, cfg, unload_projections);
    while (!precompute_h3_adaln_step(builder, w, std::max(1, cfg.num_layers))) {
    }
    return std::move(builder.table);
}

H3RopeTable build_h3_mm_rope(int text_len, int lat_h, int lat_w, const H3DitConfig& cfg) {
    if (lat_h % cfg.patch_size != 0 || lat_w % cfg.patch_size != 0) {
        throw std::runtime_error("Latent dimensions must be divisible by patch_size");
    }
    const int hp = lat_h / cfg.patch_size;
    const int wp = lat_w / cfg.patch_size;
    const int n_img = hp * wp;
    const int total = text_len + n_img;
    const int f = cfg.rope_axes_freqs;
    const int half_rot = 3 * f;

    const double area = std::sqrt(static_cast<double>(lat_h) * static_cast<double>(lat_w));
    const double r_h = static_cast<double>(lat_h) / area;
    const double r_w = static_cast<double>(lat_w) / area;
    const double o_h = (1.0 - r_h) * 0.5;
    const double o_w = (1.0 - r_w) * 0.5;

    std::vector<double> ys(static_cast<size_t>(hp));
    std::vector<double> xs(static_cast<size_t>(wp));
    for (int i = 0; i < hp; ++i) {
        ys[static_cast<size_t>(i)] = 32.0 * (o_h + (static_cast<double>(i) / static_cast<double>(hp)) * r_h);
    }
    for (int j = 0; j < wp; ++j) {
        xs[static_cast<size_t>(j)] = 32.0 * (o_w + (static_cast<double>(j) / static_cast<double>(wp)) * r_w);
    }

    std::vector<double> inv_freq(static_cast<size_t>(f));
    for (int m = 0; m < f; ++m) {
        inv_freq[static_cast<size_t>(m)] = std::pow(
            cfg.rope_theta, -static_cast<double>(m) / static_cast<double>(f));
    }

    std::vector<float> cos_host(static_cast<size_t>(total * half_rot));
    std::vector<float> sin_host(static_cast<size_t>(total * half_rot));
    auto fill_row = [&](int row, double pt, double ph, double pw) {
        const size_t base = static_cast<size_t>(row * half_rot);
        for (int m = 0; m < f; ++m) {
            const double at = pt * inv_freq[static_cast<size_t>(m)];
            const double ah = ph * inv_freq[static_cast<size_t>(m)];
            const double aw = pw * inv_freq[static_cast<size_t>(m)];
            cos_host[base + m] = static_cast<float>(std::cos(at));
            sin_host[base + m] = static_cast<float>(std::sin(at));
            cos_host[base + f + m] = static_cast<float>(std::cos(ah));
            sin_host[base + f + m] = static_cast<float>(std::sin(ah));
            cos_host[base + 2 * f + m] = static_cast<float>(std::cos(aw));
            sin_host[base + 2 * f + m] = static_cast<float>(std::sin(aw));
        }
    };

    for (int k = 0; k < text_len; ++k) {
        fill_row(k, static_cast<double>(k), 0.0, 0.0);
    }
    int idx = text_len;
    for (int i = 0; i < hp; ++i) {
        for (int j = 0; j < wp; ++j) {
            fill_row(idx++, static_cast<double>(text_len), ys[static_cast<size_t>(i)], xs[static_cast<size_t>(j)]);
        }
    }

    return H3RopeTable{
        .cos = Array(cos_host.data(), {total, 1, half_rot}, mx::float32),
        .sin = Array(sin_host.data(), {total, 1, half_rot}, mx::float32),
    };
}

Array apply_h3_partial_rope(const Array& x, const H3RopeTable& rope, const H3DitConfig& cfg) {
    const int n = x.shape(0);
    const int heads = x.shape(1);
    const int dim = x.shape(2);
    const int half_rot = 3 * cfg.rope_axes_freqs;
    const int rot_dim = 2 * half_rot;
    if (rot_dim > dim) {
        throw std::runtime_error("Partial RoPE dimension exceeds head_dim");
    }

    const auto x1 = mx::astype(mx::slice(x, {0, 0, 0}, {n, heads, half_rot}), mx::float32);
    const auto x2 = mx::astype(mx::slice(x, {0, 0, half_rot}, {n, heads, rot_dim}), mx::float32);
    const auto r1 = mx::astype(x1 * rope.cos - x2 * rope.sin, x.dtype());
    const auto r2 = mx::astype(x2 * rope.cos + x1 * rope.sin, x.dtype());
    if (rot_dim == dim) {
        return mx::concatenate({r1, r2}, -1);
    }
    const auto pass = mx::slice(x, {0, 0, rot_dim}, {n, heads, dim});
    return mx::concatenate({r1, r2, pass}, -1);
}

Array run_h3_token_refiner(const Weights& w, const Array& prompt_embeds, const H3DitConfig& cfg) {
    const bool comfy = is_comfy_h3_dit(w);
    const std::string ctx_prefix = comfy ? "condition_proj" : "context_embedder";
    const std::string ff_suffix = comfy ? ".mlp" : ".ff";
    auto x = vf::image_proj::linear_auto(mx::astype(prompt_embeds, mx::bfloat16), w, ctx_prefix);
    for (int i = 0; i < cfg.num_refiner_layers; ++i) {
        const std::string blk = refiner_block_prefix(i, comfy);
        const auto h1 = affine_rms(w, x, blk + ".norm1", cfg.rms_eps);
        x = x + block_attention(w, h1, blk + ".attn", nullptr, cfg, comfy);
        const auto h2 = affine_rms(w, x, blk + ".norm2", cfg.rms_eps);
        x = x + swiglu_ffn(w, h2, blk + ff_suffix, cfg.ffn_size, comfy);
        mx::eval(x);
    }
    x = affine_rms(w, x, "token_refiner.final_norm", cfg.rms_eps);
    mx::eval(x);
    return x;
}

void erase_h3_token_refiner_weights(Weights& w) {
    for (auto it = w.tensors.begin(); it != w.tensors.end();) {
        const std::string& name = it->first;
        if (name.starts_with("condition_proj.") ||
            name.starts_with("context_embedder.") ||
            name.starts_with("token_refiner.")) {
            it = w.tensors.erase(it);
        } else {
            ++it;
        }
    }
}

Array h3_dit_forward_step(const Weights& w, const Array& latent, const Array& refined_text,
                          const H3RopeTable& rope, float t_img, float t_text, int step_index,
                          const H3AdalnTable* adaln_table, const H3DitConfig& cfg,
                          const H3DitLayerStream* stream) {
    if (stream &&
        (stream->resident_layers < 0 || stream->resident_layers > cfg.num_layers ||
         stream->sources.size() != static_cast<size_t>(cfg.num_layers))) {
        throw std::runtime_error("H3 DiT layer stream does not match the block count");
    }
    const bool comfy = stream ? stream->comfy : is_comfy_h3_dit(w);
    const int lat_c = latent.shape(1);
    const int lat_h = latent.shape(2);
    const int lat_w = latent.shape(3);
    const int n_txt = refined_text.shape(0);

    // FP32 proj_in/video_patch_proj + bias, then enter the BF16 single-stream trunk.
    const auto patches = patchify_latent(latent, cfg.patch_size);
    const auto img_tokens = mx::astype(
        linear_bias_fp32(w, patches, comfy ? "video_patch_proj" : "proj_in"), mx::bfloat16);
    const int n_img = img_tokens.shape(0);
    auto x = mx::concatenate({mx::astype(refined_text, mx::bfloat16), img_tokens}, 0);

    // Prepare online AdaLN input only when no precomputed table is passed.
    std::optional<Array> online_adaln_in;
    int u_img = 0;
    int u_txt = 0;
    if (adaln_table) {
        u_img = adaln_table->find_timestep(t_img);
        u_txt = adaln_table->find_timestep(t_text);
    } else {
        std::vector<float> ts = {t_img};
        u_img = 0;
        if (std::fabs(t_text - t_img) <= 1e-6f) {
            u_txt = 0;
        } else {
            ts.push_back(t_text);
            u_txt = 1;
        }
        online_adaln_in = w.has("adaln_t_table")
            ? mx::astype(h3_rank8_time_embed(w, ts), mx::bfloat16)
            : mx::astype(silu(h3_time_embed(w, ts, cfg)), mx::bfloat16);
    }

    auto slice_mod = [&](const Array& mod_u36d, int u_idx, int g_idx, int chunk) {
        auto s = mx::reshape(
            mx::slice(mod_u36d, {u_idx, g_idx, chunk, 0},
                      {u_idx + 1, g_idx + 1, chunk + 1, cfg.hidden_size}),
            {1, cfg.hidden_size});
        return s.dtype() == mx::bfloat16 ? s : mx::astype(s, mx::bfloat16);
    };

    auto apply_rms_mod = [&](const Array& in_x, const std::string& norm_prefix,
                             const Array& mod_u36d, int beta_c, int gamma_c) {
        const auto b_txt = slice_mod(mod_u36d, u_txt, 1, beta_c);
        const auto g_txt = slice_mod(mod_u36d, u_txt, 1, gamma_c);
        const auto b_img = slice_mod(mod_u36d, u_img, 0, beta_c);
        const auto g_img = slice_mod(mod_u36d, u_img, 0, gamma_c);
        return h3_rms_adaln_dual(
            in_x, w.get(norm_prefix + ".weight"), g_txt, b_txt, g_img, b_img, n_txt, cfg.rms_eps);
    };

    auto apply_gated_residual = [&](const Array& in_x, const Array& delta,
                                    const Array& mod_u36d, int alpha_c) {
        const auto a_txt = slice_mod(mod_u36d, u_txt, 1, alpha_c);
        const auto a_img = slice_mod(mod_u36d, u_img, 0, alpha_c);
        return h3_gated_residual_dual(in_x, delta, a_txt, a_img, n_txt);
    };

    auto apply_gated_residual_rms_mod = [&](const Array& in_x, const Array& delta,
                                            const Array& res_mod, int alpha_c,
                                            const std::string& norm_prefix,
                                            const Array& norm_mod, int beta_c, int gamma_c) {
        const auto a_txt = slice_mod(res_mod, u_txt, 1, alpha_c);
        const auto a_img = slice_mod(res_mod, u_img, 0, alpha_c);
        const auto b_txt = slice_mod(norm_mod, u_txt, 1, beta_c);
        const auto g_txt = slice_mod(norm_mod, u_txt, 1, gamma_c);
        const auto b_img = slice_mod(norm_mod, u_img, 0, beta_c);
        const auto g_img = slice_mod(norm_mod, u_img, 0, gamma_c);
        return h3_gated_residual_rms_adaln_dual(
            in_x, delta, a_txt, a_img, w.get(norm_prefix + ".weight"),
            g_txt, b_txt, g_img, b_img, n_txt, cfg.rms_eps);
    };

    auto load_block_mod = [&](int layer_idx) -> Array {
        const std::string blk = block_prefix(layer_idx, comfy);
        if (adaln_table) {
            return adaln_table->blocks[static_cast<size_t>(layer_idx)];
        }
        auto mod = linear_with_optional_bias(w, *online_adaln_in, blk + ".adaln_proj.linear");
        if (mod.dtype() != mx::bfloat16) {
            mod = mx::astype(mod, mx::bfloat16);
        }
        return mx::reshape(mod, {online_adaln_in->shape(0), 3, 6, cfg.hidden_size});
    };

    const std::string ff_suffix = comfy ? ".mlp" : ".ff";
    if (cfg.num_layers > 0) {
        const bool has_streamed = stream != nullptr && stream->resident_layers < cfg.num_layers;
        const auto is_streamed = [&](int layer) {
            return has_streamed && layer >= stream->resident_layers && layer < cfg.num_layers;
        };
        std::optional<Weights> streamed_block;
        std::optional<Weights> next_block;
        if (is_streamed(0)) {
            streamed_block.emplace(materialize_h3_streamed_block(w, *stream, 0));
            async_eval_weights(*streamed_block);
        }

        Array mod_u36d = load_block_mod(0);
        Array h1 = apply_rms_mod(x, block_prefix(0, comfy) + ".norm1", mod_u36d, 0, 1);
        for (int i = 0; i < cfg.num_layers; ++i) {
            if (has_streamed) {
                if (is_streamed(i)) {
                    if (next_block) {
                        streamed_block = std::move(next_block);
                        next_block.reset();
                    } else if (!streamed_block) {
                        streamed_block.emplace(materialize_h3_streamed_block(w, *stream, i));
                    }
                } else {
                    streamed_block.reset();
                }
                if (is_streamed(i + 1)) {
                    next_block.emplace(materialize_h3_streamed_block(w, *stream, i + 1));
                    async_eval_weights(*next_block);
                }
            }
            const Weights& bw = streamed_block ? *streamed_block : w;
            const std::string blk = block_prefix(i, comfy);
            const auto attn_out = block_attention(bw, h1, blk + ".attn", &rope, cfg, comfy);
            auto [x_mid, h2] = apply_gated_residual_rms_mod(
                x, attn_out, mod_u36d, 2, blk + ".norm2", mod_u36d, 3, 4);
            x = std::move(x_mid);

            const auto ffn_out = swiglu_ffn(bw, h2, blk + ff_suffix, cfg.ffn_size, comfy);
            if (i + 1 < cfg.num_layers) {
                Array next_mod = load_block_mod(i + 1);
                auto [x_next, h1_next] = apply_gated_residual_rms_mod(
                    x, ffn_out, mod_u36d, 5, block_prefix(i + 1, comfy) + ".norm1", next_mod, 0, 1);
                x = std::move(x_next);
                h1 = std::move(h1_next);
                mod_u36d = std::move(next_mod);
                mx::eval(x, h1);
            } else {
                x = apply_gated_residual(x, ffn_out, mod_u36d, 5);
                mx::eval(x);
            }
            if (streamed_block) {
                streamed_block.reset();
                if (mx::get_cache_memory() > (512ULL << 20)) {
                    mx::synchronize();
                    mx::clear_cache();
                }
            }
        }
    }

    // Read out image tokens through affine norm_out.norm/final_layer.norm + (shift, scale) -> FP32 PDD head.
    const auto x_img = mx::slice(x, {n_txt, 0}, {n_txt + n_img, cfg.hidden_size});
    const std::string norm_out_linear = comfy ? "final_layer.adaln_proj.linear" : "norm_out.linear";
    Array norm_mod = adaln_table
        ? adaln_table->norm_out
        : linear_with_optional_bias(w, *online_adaln_in, norm_out_linear);
    if (!adaln_table) {
        if (norm_mod.dtype() != mx::bfloat16) {
            norm_mod = mx::astype(norm_mod, mx::bfloat16);
        }
        norm_mod = mx::reshape(norm_mod, {online_adaln_in->shape(0), 2, cfg.hidden_size});
    }
    const auto shift = mx::reshape(
        mx::slice(norm_mod, {u_img, 0, 0}, {u_img + 1, 1, cfg.hidden_size}), {1, cfg.hidden_size});
    const auto scale = mx::reshape(
        mx::slice(norm_mod, {u_img, 1, 0}, {u_img + 1, 2, cfg.hidden_size}), {1, cfg.hidden_size});
    const auto normed_img = affine_rms(w, x_img, comfy ? "final_layer.norm" : "norm_out.norm", cfg.rms_eps)
        * (mx::astype(Array(1.0f), mx::bfloat16) + scale) + shift;

    if (step_index < 0 || step_index >= cfg.num_pdd_heads) {
        throw std::runtime_error("H3 PDD step_index out of range for PDD readout heads");
    }
    Array vel_tokens(0.0f);
    if (comfy) {
        const int patch_dim = lat_c * cfg.patch_size * cfg.patch_size;
        const auto& wt = w.get("final_layer.video_out.weight");
        if (wt.ndim() != 2 || wt.shape(0) != cfg.num_pdd_heads * patch_dim || wt.shape(1) != cfg.hidden_size) {
            throw std::runtime_error("Invalid final_layer.video_out.weight shape");
        }
        const auto x32 = normed_img.dtype() == mx::float32 ? normed_img : mx::astype(normed_img, mx::float32);
        const auto wt0_raw = mx::slice(wt, {0, 0}, {patch_dim, cfg.hidden_size});
        Array wt32 = wt0_raw.dtype() == mx::float32 ? wt0_raw : mx::astype(wt0_raw, mx::float32);
        if (step_index > 0) {
            // Comfy final_layer.video_out stores head 0 as base and heads 1..5 as deltas relative to head 0.
            const int row0 = step_index * patch_dim;
            const int row1 = row0 + patch_dim;
            const auto wtk_raw = mx::slice(wt, {row0, 0}, {row1, cfg.hidden_size});
            const auto wtk32 = wtk_raw.dtype() == mx::float32 ? wtk_raw : mx::astype(wtk_raw, mx::float32);
            wt32 = wt32 + wtk32;
        }
        vel_tokens = mx::matmul(x32, mx::transpose(wt32));
        if (w.has("final_layer.video_out.bias")) {
            const auto& b = w.get("final_layer.video_out.bias");
            if (b.ndim() != 1 || b.shape(0) != cfg.num_pdd_heads * patch_dim) {
                throw std::runtime_error("Invalid final_layer.video_out.bias shape");
            }
            const auto b0_raw = mx::slice(b, {0}, {patch_dim});
            Array b32 = b0_raw.dtype() == mx::float32 ? b0_raw : mx::astype(b0_raw, mx::float32);
            if (step_index > 0) {
                const int row0 = step_index * patch_dim;
                const int row1 = row0 + patch_dim;
                const auto bk_raw = mx::slice(b, {row0}, {row1});
                const auto bk32 = bk_raw.dtype() == mx::float32 ? bk_raw : mx::astype(bk_raw, mx::float32);
                b32 = b32 + bk32;
            }
            vel_tokens = vel_tokens + b32;
        }
    } else {
        const std::string head_prefix = "pdd_proj_out." + std::to_string(step_index);
        vel_tokens = linear_bias_fp32(w, normed_img, head_prefix);
    }
    return unpatchify_latent(vel_tokens, lat_c, lat_h, lat_w, cfg.patch_size);
}

} // namespace vf::h3
