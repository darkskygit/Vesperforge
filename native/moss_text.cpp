#include "moss.hpp"
#include "attention.hpp"
#include "metal_kernel.hpp"
#include "pinned_fd_reader.hpp"
#include "stream_sync.hpp"

#include <mlx/primitives.h>

#include <fcntl.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace vf::moss {
namespace {

constexpr int num_layers = 32;
constexpr int key_heads = 16;
constexpr int value_heads = 32;
constexpr int head_dim = 128;
constexpr int key_width = key_heads * head_dim;
constexpr int value_width = value_heads * head_dim;
constexpr int conv_width = 2 * key_width + value_width;
constexpr std::string_view kTextRoot = "model.language_model.";
constexpr std::string_view kLayersPrefix = "model.language_model.layers.";
constexpr std::string_view kEmbedKey = "model.language_model.embed_tokens.weight";

std::atomic<uint64_t> g_moss_deltanet_rms_norm_silu_hits{0};

// Set VESPERFORGE_MOSS_TEXT_FUSED=0 to disable the fused MOSS DeltaNet
// RMSNorm and SiLU gate Metal kernel for A/B runs.
bool moss_text_fused_enabled() {
    const char* value = std::getenv("VESPERFORGE_MOSS_TEXT_FUSED");
    return !(value && value[0] == '0' && value[1] == '\0');
}

bool is_moss_row_contiguous(const Array& a, int depth = 0) {
    if (depth > 16) {
        return false;
    }
    if (a.status() != Array::Status::unscheduled) {
        return a.flags().row_contiguous;
    }
    if (!a.has_primitive()) {
        return false;
    }
    const std::string_view op = a.primitive().name();
    if (op == "Reshape" || op == "Squeeze" || op == "ExpandDims" || op == "AsType" ||
        op == "Copy" || op == "Abs" || op == "Sqrt" || op == "Cos" || op == "Sin") {
        return a.inputs().size() == 1 && is_moss_row_contiguous(a.inputs()[0], depth + 1);
    }
    if (op.starts_with("Compiled")) {
        if (a.inputs().empty()) {
            return false;
        }
        for (const auto& in : a.inputs()) {
            if (in.size() == 1) {
                continue;
            }
            if (!is_moss_row_contiguous(in, depth + 1)) {
                return false;
            }
        }
        return true;
    }
    if (op == "Add" || op == "Subtract" || op == "Multiply" || op == "Divide" ||
        op == "Maximum" || op == "Minimum") {
        if (a.inputs().empty()) {
            return false;
        }
        for (const auto& raw_in : a.inputs()) {
            const Array& in = (raw_in.status() == Array::Status::unscheduled &&
                               raw_in.has_primitive() &&
                               std::string_view(raw_in.primitive().name()) == "Broadcast" &&
                               raw_in.inputs().size() == 1)
                                  ? raw_in.inputs()[0]
                                  : raw_in;
            if (in.size() == 1) {
                continue;
            }
            if (in.shape() == a.shape()) {
                if (!is_moss_row_contiguous(in, depth + 1)) {
                    return false;
                }
            } else if (a.ndim() >= 1 && in.size() == static_cast<size_t>(a.shape(-1)) &&
                       in.shape(-1) == a.shape(-1)) {
                if (!is_moss_row_contiguous(in, depth + 1)) {
                    return false;
                }
            } else {
                return false;
            }
        }
        return true;
    }
    return op == "Matmul" || op == "QuantizedMatmul" || op == "GatherQMM" ||
           op == "CustomKernel" || op == "Concatenate" || op == "Load" ||
           op == "AddMM" || op == "Full" || op == "RandomBits" || op == "RMSNorm";
}

inline constexpr auto kMossDeltanetRmsNormSiluHeader = R"metal(
template <typename U>
METAL_FUNC U vf_moss_sigmoid(U x) {
    const U tail = U(1) / (U(1) + U(metal::precise::exp(metal::fabs(x))));
    return x < U(0) ? tail : (U(1) - tail);
}
template <>
METAL_FUNC half vf_moss_sigmoid<half>(half x) {
    const float xf = float(x);
    const float tail = 1.0f / (1.0f + metal::precise::exp(metal::fabs(xf)));
    return half(xf < 0.0f ? tail : (1.0f - tail));
}
)metal";

inline constexpr auto kMossDeltanetRmsNormSiluSrc = R"metal(
    #pragma clang fp contract(off)
    const size_t head = size_t(threadgroup_position_in_grid.x);
    const size_t row = size_t(threadgroup_position_in_grid.y);
    const uint lane = thread_index_in_simdgroup;
    const size_t d4 = size_t(dim) >> 2;
    const size_t base4 = (row * size_t(heads) + head) * d4;
    const device packed_vec<T, 4>* x4 = (const device packed_vec<T, 4>*)x + base4;
    const device packed_vec<T, 4>* z4 = (const device packed_vec<T, 4>*)z + base4;
    const device packed_vec<T, 4>* nw4 = (const device packed_vec<T, 4>*)norm_w;
    device packed_vec<T, 4>* o4 = (device packed_vec<T, 4>*)out + base4;

    float4 xv = float4(0.0f);
    float sq = 0.0f;
    if (size_t(lane) < d4) {
        xv = float4(vec<T, 4>(x4[lane]));
        sq = metal::fma(xv.x, xv.x, sq);
        sq = metal::fma(xv.y, xv.y, sq);
        sq = metal::fma(xv.z, xv.z, sq);
        sq = metal::fma(xv.w, xv.w, sq);
    }
    const float inv_rms = metal::precise::rsqrt(simd_sum(sq) / float(dim) + eps);
    if (size_t(lane) < d4) {
        const vec<T, 4> nw = vec<T, 4>(nw4[lane]);
        const vec<T, 4> normed = nw * vec<T, 4>(xv * inv_rms);
        const vec<T, 4> zv = vec<T, 4>(z4[lane]);
        vec<T, 4> res;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            const T sig = vf_moss_sigmoid<T>(zv[i]);
            const T sz = zv[i] * sig;
            res[i] = normed[i] * sz;
        }
        o4[lane] = packed_vec<T, 4>(res);
    }
)metal";

Array centered_norm(const Weights& w, const Array& x, const std::string& name) {
    return attention_detail::centered_norm(x, w.get(name + ".weight"));
}

Array unit_keys(const Array& x) {
    const auto f = mx::astype(x, mx::float32);
    const auto norm = mx::maximum(mx::sqrt(mx::sum(mx::square(f), -1, true)), Array(1e-12f));
    return mx::astype(mx::astype(f / norm, x.dtype()), mx::float32);
}

Array delta(const Weights& w, const Array& x, const std::string& name) {
    const int rows = x.shape(0);
    const auto qkv = linear(w, x, name + ".in_proj_qkv");
    const auto z = linear(w, x, name + ".in_proj_z");
    auto input = mx::concatenate({mx::zeros({3, conv_width}, x.dtype()), qkv}, 0);
    auto filter = mx::transpose(w.get(name + ".conv1d.weight"), {0, 2, 1});
    const auto projected = silu(mx::squeeze(mx::conv1d(mx::expand_dims(input, 0), filter, 1, 0, 1, conv_width), 0));
    const auto qshape = mx::Shape{1, rows, key_heads, head_dim};
    const auto q = unit_keys(mx::reshape(mx::slice(projected, {0, 0}, {rows, key_width}), qshape))
        / std::sqrt(static_cast<float>(head_dim));
    const auto k = unit_keys(mx::reshape(mx::slice(projected, {0, key_width}, {rows, 2 * key_width}), qshape));
    const auto v = mx::reshape(mx::slice(projected, {0, 2 * key_width}, {rows, conv_width}),
                               {1, rows, value_heads, head_dim});
    const auto a = mx::astype(linear(w, x, name + ".in_proj_a"), mx::float32);
    const auto log_decay = -mx::exp(mx::astype(w.get(name + ".A_log"), mx::float32))
        * mx::logaddexp(a + mx::astype(w.get(name + ".dt_bias"), mx::float32), Array(0.0f));
    const auto beta = mx::sigmoid(linear(w, x, name + ".in_proj_b"));
    const auto scanned = attention_detail::delta_scan<value_heads>(
        q, k, v, mx::expand_dims(mx::exp(log_decay), 0), mx::expand_dims(beta, 0), std::nullopt);
    const auto out = mx::reshape(mx::astype(scanned[0], x.dtype()), {rows, value_heads, head_dim});
    const auto gated = deltanet_rms_norm_silu_gate(
        out, mx::reshape(z, out.shape()), w.get(name + ".norm.weight"), 1e-6f);
    return linear(w, mx::reshape(gated, {rows, value_width}), name + ".out_proj");
}

Array gated_attention(const Weights& w, const Array& x, const std::string& name,
                      const Array& positions, const attention_detail::RotaryEmbedding& rotary) {
    constexpr int heads = 16, kv_heads = 4, dimension = 256;
    const int rows = x.shape(0);
    const auto qg = mx::reshape(linear(w, x, name + ".q_proj"), {rows, heads, 2 * dimension});
    const auto q = mx::slice(qg, {0, 0, 0}, {rows, heads, dimension});
    const auto gate = mx::slice(qg, {0, 0, dimension}, {rows, heads, 2 * dimension});
    const auto k = mx::reshape(linear(w, x, name + ".k_proj"), {rows, kv_heads, dimension});
    const auto v = mx::reshape(linear(w, x, name + ".v_proj"), k.shape());
    const auto qr = attention_detail::rope(centered_norm(w, q, name + ".q_norm"), positions, rotary);
    const auto kr = attention_detail::rope(centered_norm(w, k, name + ".k_norm"), positions, rotary);
    const auto attended = attention_heads(qr, kr, v, 1.0f / 16.0f, "causal");
    return linear(w, attended * mx::sigmoid(mx::reshape(gate, attended.shape())), name + ".o_proj");
}

Array run_layer(const Weights& w, const Array& x, int layer,
                const Array& positions, const attention_detail::RotaryEmbedding& rotary) {
    const auto name = std::string(kLayersPrefix) + std::to_string(layer);
    const auto normed = centered_norm(w, x, name + ".input_layernorm");
    auto h = x + (layer % 4 == 3
        ? gated_attention(w, normed, name + ".self_attn", positions, rotary)
        : delta(w, normed, name + ".linear_attn"));
    const auto y = centered_norm(w, h, name + ".post_attention_layernorm");
    return h + linear(w, silu(linear(w, y, name + ".mlp.gate_proj"))
                         * linear(w, y, name + ".mlp.up_proj"), name + ".mlp.down_proj");
}

Array build_positions(int rows) {
    const auto p = mx::arange(rows, mx::int32);
    return mx::stack({p, p, p}, 1);
}

size_t query_working_set_bytes() {
    if (!mx::metal::is_available()) {
        return 0;
    }
    const auto& info = mx::device_info(mx::Device::gpu);
    const auto it = info.find("max_recommended_working_set_size");
    if (it == info.end() || !std::holds_alternative<size_t>(it->second)) {
        return 0;
    }
    return std::get<size_t>(it->second);
}

int open_text_encoder_fd(const char* path) {
    if (!path || !*path) {
        throw std::runtime_error("MOSS text encoder path is empty");
    }
    const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw std::runtime_error(std::string("Cannot open MOSS text encoder: ") + path);
    }
    return fd;
}

void pread_exact(int fd, char* dst, size_t n, size_t offset, const char* path) {
    size_t done = 0;
    while (done < n) {
        const ssize_t got = ::pread(fd, dst + done, n - done, static_cast<off_t>(offset + done));
        if (got < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(std::string("Failed to read MOSS text encoder header: ") + path);
        }
        if (got == 0) {
            throw std::runtime_error(std::string("Unexpected EOF reading MOSS text encoder header: ") + path);
        }
        done += static_cast<size_t>(got);
    }
}

struct SafetensorsEmbedMeta {
    mx::Dtype dtype = mx::bfloat16;
    size_t elem_bytes = 2;
    size_t vocab = 0;
    size_t hidden = 0;
    size_t data_offset = 0;
};

struct SafetensorsHeaderSummary {
    size_t text_weight_bytes = 0;
    std::optional<SafetensorsEmbedMeta> embed_meta;
};

bool parse_json_u64_array(std::string_view obj, std::string_view key, std::vector<uint64_t>& out) {
    out.clear();
    const std::string needle = "\"" + std::string(key) + "\"";
    size_t pos = obj.find(needle);
    if (pos == std::string_view::npos) {
        return false;
    }
    pos = obj.find(':', pos + needle.size());
    if (pos == std::string_view::npos) {
        return false;
    }
    const size_t open = obj.find('[', pos + 1);
    const size_t close = open == std::string_view::npos ? std::string_view::npos : obj.find(']', open + 1);
    if (open == std::string_view::npos || close == std::string_view::npos) {
        return false;
    }
    size_t cur = open + 1;
    while (cur < close) {
        while (cur < close && (obj[cur] == ' ' || obj[cur] == '\t' || obj[cur] == '\n' ||
                               obj[cur] == '\r' || obj[cur] == ',')) {
            ++cur;
        }
        if (cur >= close) {
            break;
        }
        if (obj[cur] < '0' || obj[cur] > '9') {
            return false;
        }
        uint64_t val = 0;
        while (cur < close && obj[cur] >= '0' && obj[cur] <= '9') {
            val = val * 10u + static_cast<uint64_t>(obj[cur] - '0');
            ++cur;
        }
        out.push_back(val);
    }
    return !out.empty();
}

std::optional<std::string_view> parse_json_string(std::string_view obj, std::string_view key) {
    const std::string needle = "\"" + std::string(key) + "\"";
    size_t pos = obj.find(needle);
    if (pos == std::string_view::npos) {
        return std::nullopt;
    }
    pos = obj.find(':', pos + needle.size());
    if (pos == std::string_view::npos) {
        return std::nullopt;
    }
    const size_t q1 = obj.find('"', pos + 1);
    const size_t q2 = q1 == std::string_view::npos ? std::string_view::npos : obj.find('"', q1 + 1);
    if (q1 == std::string_view::npos || q2 == std::string_view::npos) {
        return std::nullopt;
    }
    return obj.substr(q1 + 1, q2 - q1 - 1);
}

// Reads and scans the SafeTensors JSON header once over top-level entries (skipping
// "__metadata__") to compute total model.language_model.* weight bytes and optional
// embed_tokens row metadata.
SafetensorsHeaderSummary inspect_safetensors_header(int fd, const char* path) {
    SafetensorsHeaderSummary summary{};
    uint8_t len_bytes[8] = {};
    pread_exact(fd, reinterpret_cast<char*>(len_bytes), sizeof(len_bytes), 0, path);
    uint64_t header_len = 0;
    for (int i = 0; i < 8; ++i) {
        header_len |= static_cast<uint64_t>(len_bytes[i]) << (8 * i);
    }
    if (header_len == 0 || header_len > (64u << 20)) {
        return summary;
    }
    std::string header(static_cast<size_t>(header_len), '\0');
    pread_exact(fd, header.data(), header.size(), 8, path);

    size_t pos = header.find('{');
    if (pos == std::string::npos) {
        return summary;
    }
    ++pos;
    auto skip_ws = [&](size_t& p) {
        while (p < header.size() &&
               (header[p] == ' ' || header[p] == '\t' || header[p] == '\n' ||
                header[p] == '\r' || header[p] == ',')) {
            ++p;
        }
    };

    std::vector<uint64_t> shape;
    std::vector<uint64_t> offsets;
    while (pos < header.size()) {
        skip_ws(pos);
        if (pos >= header.size() || header[pos] == '}') {
            break;
        }
        if (header[pos] != '"') {
            break;
        }
        const size_t key_start = pos + 1;
        size_t key_end = key_start;
        while (key_end < header.size() && header[key_end] != '"') {
            if (header[key_end] == '\\' && key_end + 1 < header.size()) {
                key_end += 2;
            } else {
                ++key_end;
            }
        }
        if (key_end >= header.size()) {
            break;
        }
        const std::string_view key(header.data() + key_start, key_end - key_start);
        pos = key_end + 1;
        const size_t colon = header.find(':', pos);
        if (colon == std::string::npos) {
            break;
        }
        pos = colon + 1;
        skip_ws(pos);
        if (pos >= header.size() || header[pos] != '{') {
            break;
        }
        int depth = 0;
        bool in_str = false;
        const size_t obj_start = pos;
        size_t obj_end = pos;
        for (; obj_end < header.size(); ++obj_end) {
            const char ch = header[obj_end];
            if (ch == '"' && (obj_end == obj_start || header[obj_end - 1] != '\\')) {
                in_str = !in_str;
            } else if (!in_str) {
                if (ch == '{') {
                    ++depth;
                } else if (ch == '}') {
                    --depth;
                    if (depth == 0) {
                        break;
                    }
                }
            }
        }
        if (obj_end >= header.size() || depth != 0) {
            break;
        }
        if (key != "__metadata__" && key.starts_with(kTextRoot)) {
            const std::string_view obj(header.data() + obj_start, obj_end - obj_start + 1);
            if (parse_json_u64_array(obj, "data_offsets", offsets) &&
                offsets.size() == 2 && offsets[1] >= offsets[0]) {
                summary.text_weight_bytes += static_cast<size_t>(offsets[1] - offsets[0]);
                if (key == kEmbedKey) {
                    const auto dtype_str = parse_json_string(obj, "dtype");
                    if (dtype_str && parse_json_u64_array(obj, "shape", shape) &&
                        shape.size() == 2 && shape[0] > 0 && shape[1] > 0) {
                        SafetensorsEmbedMeta meta{};
                        bool supported = false;
                        if (*dtype_str == "BF16") {
                            meta.dtype = mx::bfloat16;
                            meta.elem_bytes = 2;
                            supported = true;
                        } else if (*dtype_str == "F16") {
                            meta.dtype = mx::float16;
                            meta.elem_bytes = 2;
                            supported = true;
                        } else if (*dtype_str == "F32") {
                            meta.dtype = mx::float32;
                            meta.elem_bytes = 4;
                            supported = true;
                        }
                        if (supported && offsets[1] - offsets[0] == shape[0] * shape[1] * meta.elem_bytes) {
                            meta.vocab = static_cast<size_t>(shape[0]);
                            meta.hidden = static_cast<size_t>(shape[1]);
                            meta.data_offset = static_cast<size_t>(8 + header_len + offsets[0]);
                            summary.embed_meta = meta;
                        }
                    }
                }
            }
        }
        pos = obj_end + 1;
    }
    return summary;
}

Array read_embedding_rows(vf::PinnedFdReader& reader,
                          const SafetensorsEmbedMeta& meta,
                          std::span<const uint32_t> ids) {
    const int rows = static_cast<int>(ids.size());
    const int hidden = static_cast<int>(meta.hidden);
    if (rows == 0) {
        return mx::zeros({0, hidden}, meta.dtype);
    }
    const size_t row_bytes = meta.hidden * meta.elem_bytes;
    std::vector<uint8_t> buf(ids.size() * row_bytes);
    for (size_t i = 0; i < ids.size(); ++i) {
        const size_t id = static_cast<size_t>(ids[i]);
        if (id >= meta.vocab) {
            throw std::out_of_range("MOSS text encoder token ID out of vocabulary range");
        }
        reader.read(reinterpret_cast<char*>(buf.data() + i * row_bytes),
                    row_bytes,
                    meta.data_offset + id * row_bytes);
    }
    if (meta.dtype == mx::bfloat16) {
        return Array(reinterpret_cast<const mx::bfloat16_t*>(buf.data()), {rows, hidden}, mx::bfloat16);
    }
    if (meta.dtype == mx::float16) {
        return Array(reinterpret_cast<const mx::float16_t*>(buf.data()), {rows, hidden}, mx::float16);
    }
    return Array(reinterpret_cast<const float*>(buf.data()), {rows, hidden}, mx::float32);
}

void async_eval_layer(const Weights& lw) {
    std::vector<Array> pending;
    pending.reserve(lw.tensors.size());
    for (const auto& [key, value] : lw.tensors) {
        if (!value.is_available()) {
            pending.push_back(value);
        }
    }
    if (!pending.empty()) {
        vf::async_eval(std::move(pending));
    }
}

bool parse_layer_index(std::string_view name, int& out_layer) {
    if (!name.starts_with(kLayersPrefix)) {
        return false;
    }
    const std::string_view rest = name.substr(kLayersPrefix.size());
    const size_t dot = rest.find('.');
    if (dot == std::string_view::npos || dot == 0) {
        return false;
    }
    int idx = 0;
    for (size_t i = 0; i < dot; ++i) {
        if (rest[i] < '0' || rest[i] > '9') {
            return false;
        }
        idx = idx * 10 + (rest[i] - '0');
    }
    if (idx < 0 || idx >= num_layers) {
        return false;
    }
    out_layer = idx;
    return true;
}

EncodedTextPair run_streaming_with_reader(std::shared_ptr<vf::PinnedFdReader> reader,
                                          std::unordered_map<std::string, Array>& raw_tensors,
                                          const std::optional<SafetensorsEmbedMeta>& embed_meta,
                                          std::span<const uint32_t> positive_ids,
                                          std::optional<std::span<const uint32_t>> negative_ids) {
    const bool has_neg = negative_ids.has_value();
    const bool identical = has_neg && negative_ids->size() == positive_ids.size() &&
        std::equal(positive_ids.begin(), positive_ids.end(), negative_ids->begin());
    const bool run_neg = has_neg && !identical;

    std::array<Weights, num_layers> layers;
    Weights final_norm;
    Weights embed_fallback;
    const bool quantized_embed = raw_tensors.contains("model.language_model.embed_tokens.scales");
    const bool use_direct_embed = !quantized_embed && embed_meta.has_value();

    for (auto& [name, tensor] : raw_tensors) {
        if (!name.starts_with(kTextRoot)) {
            continue;
        }
        int layer = -1;
        if (parse_layer_index(name, layer)) {
            layers[static_cast<size_t>(layer)].tensors.emplace(name, std::move(tensor));
        } else if (name.starts_with("model.language_model.norm.")) {
            final_norm.tensors.emplace(name, std::move(tensor));
        } else if (!use_direct_embed && name.starts_with("model.language_model.embed_tokens.")) {
            embed_fallback.tensors.emplace(name, std::move(tensor));
        }
    }
    raw_tensors.clear();

    Array x_pos(0.0f);
    std::optional<Array> x_neg;
    if (use_direct_embed) {
        x_pos = read_embedding_rows(*reader, *embed_meta, positive_ids);
        if (run_neg) {
            x_neg.emplace(read_embedding_rows(*reader, *embed_meta, *negative_ids));
        }
    } else {
        const auto pos_rows = static_cast<int>(positive_ids.size());
        x_pos = embed_fallback.embedding(
            Array(positive_ids.data(), {pos_rows}, mx::uint32),
            std::string(kTextRoot) + "embed_tokens");
        if (run_neg) {
            const auto neg_rows = static_cast<int>(negative_ids->size());
            x_neg.emplace(embed_fallback.embedding(
                Array(negative_ids->data(), {neg_rows}, mx::uint32),
                std::string(kTextRoot) + "embed_tokens"));
            mx::eval(x_pos, *x_neg);
        } else {
            mx::eval(x_pos);
        }
        embed_fallback.tensors.clear();
        mx::synchronize();
        mx::clear_cache();
    }

    const auto positions_pos = build_positions(static_cast<int>(positive_ids.size()));
    std::optional<Array> positions_neg;
    if (run_neg) {
        positions_neg.emplace(build_positions(static_cast<int>(negative_ids->size())));
    }
    const attention_detail::RotaryEmbedding rotary(false);

    // Kick off layer 0 before entering the loop so layer 1 prefetch never blocks layer 0.
    async_eval_layer(layers[0]);
    for (int i = 0; i < num_layers; ++i) {
        Weights lw = std::move(layers[static_cast<size_t>(i)]);
        if (i + 1 < num_layers) {
            async_eval_layer(layers[static_cast<size_t>(i + 1)]);
        }
        x_pos = run_layer(lw, x_pos, i, positions_pos, rotary);
        if (x_neg) {
            x_neg = run_layer(lw, *x_neg, i, *positions_neg, rotary);
            mx::eval(x_pos, *x_neg);
        } else {
            mx::eval(x_pos);
        }
        lw.tensors.clear();
        mx::synchronize();
        mx::clear_cache();
    }

    x_pos = centered_norm(final_norm, x_pos, std::string(kTextRoot) + "norm");
    if (x_neg) {
        x_neg = centered_norm(final_norm, *x_neg, std::string(kTextRoot) + "norm");
        mx::eval(x_pos, *x_neg);
    } else {
        mx::eval(x_pos);
    }
    final_norm.tensors.clear();
    vf::sync_current_thread_streams();
    mx::clear_cache();

    EncodedTextPair out;
    out.positive = std::move(x_pos);
    if (identical) {
        out.negative.emplace(out.positive);
    } else if (x_neg) {
        out.negative.emplace(std::move(*x_neg));
    }
    return out;
}

EncodedTextPair run_streaming_from_fd(int fd,
                                      const char* path,
                                      const std::optional<SafetensorsEmbedMeta>& embed_meta,
                                      std::span<const uint32_t> positive_ids,
                                      std::optional<std::span<const uint32_t>> negative_ids) {
    std::shared_ptr<vf::PinnedFdReader> reader;
    try {
        reader = std::make_shared<vf::PinnedFdReader>(fd, std::string(path), true);
    } catch (...) {
        ::close(fd);
        throw;
    }
    ::close(fd);
    auto [raw_tensors, metadata] = mx::load_safetensors(reader, mx::Device::cpu);
    (void)metadata;
    return run_streaming_with_reader(std::move(reader), raw_tensors, embed_meta, positive_ids, negative_ids);
}

} // namespace

uint64_t deltanet_rms_norm_silu_gate_hit_count() noexcept {
    return g_moss_deltanet_rms_norm_silu_hits.load(std::memory_order_relaxed);
}

void reset_deltanet_rms_norm_silu_gate_hit_count() noexcept {
    g_moss_deltanet_rms_norm_silu_hits.store(0, std::memory_order_relaxed);
}

Array deltanet_rms_norm_silu_gate(const Array& out, const Array& z, const Array& norm_w, float eps) {
    const bool dtype_ok = out.dtype() == mx::bfloat16 || out.dtype() == mx::float16 ||
                          out.dtype() == mx::float32;
    const bool shape_ok =
        mx::default_device() == mx::Device::gpu && dtype_ok &&
        z.dtype() == out.dtype() && norm_w.dtype() == out.dtype() &&
        out.ndim() == 3 && z.ndim() == 3 && norm_w.ndim() == 1 &&
        out.shape() == z.shape() &&
        out.shape(0) > 0 && out.shape(1) > 0 &&
        out.shape(2) >= 16 && out.shape(2) <= 128 && (out.shape(2) % 4) == 0 &&
        norm_w.shape(0) == out.shape(2) &&
        out.size() >= 8 && z.size() >= 8 && norm_w.size() >= 8 &&
        static_cast<int64_t>(out.shape(1)) * 32 <= std::numeric_limits<int32_t>::max() &&
        is_moss_row_contiguous(out) && is_moss_row_contiguous(z) && is_moss_row_contiguous(norm_w);
    if (shape_ok && moss_text_fused_enabled()) {
        g_moss_deltanet_rms_norm_silu_hits.fetch_add(1, std::memory_order_relaxed);
        const int rows = out.shape(0);
        const int heads = out.shape(1);
        const int dim = out.shape(2);
        static const auto kernel = vf::metal_kernel(
            "vf_moss_deltanet_rms_norm_silu",
            {"x", "z", "norm_w", "heads", "dim", "eps"},
            {"out"},
            kMossDeltanetRmsNormSiluSrc,
            kMossDeltanetRmsNormSiluHeader,
            true,
            false);
        return kernel(
            {mx::contiguous(out), mx::contiguous(z), mx::contiguous(norm_w),
             Array(heads, mx::int32), Array(dim, mx::int32), Array(eps, mx::float32)},
            {out.shape()},
            {out.dtype()},
            {heads * 32, rows, 1},
            {32, 1, 1},
            {{"T", out.dtype()}},
            std::nullopt,
            false,
            {})[0];
    }
    return mx::fast::rms_norm(out, norm_w, eps) * silu(z);
}

uint64_t host_memory_bytes() {
    uint64_t memsize = 0;
    size_t len = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) != 0) {
        return 0;
    }
    return memsize;
}

Array encode(const Weights& w, std::span<const uint32_t> ids) {
    const std::string root(kTextRoot);
    const auto rows = static_cast<int>(ids.size());
    auto x = w.embedding(Array(ids.data(), {rows}, mx::uint32), root + "embed_tokens");
    const auto positions = build_positions(rows);
    const attention_detail::RotaryEmbedding rotary(false);
    for (int i = 0; i < num_layers; ++i) {
        x = run_layer(w, x, i, positions, rotary);
        mx::eval(x);
    }
    return centered_norm(w, x, root + "norm");
}

bool should_stream_text_encoder(size_t weight_bytes,
                                size_t working_set_bytes,
                                uint64_t host_memory_bytes) {
    // Reserve 12% of the Metal working set and cap at 13/16 of host RAM, keeping
    // 1 GiB of headroom for text activations and allocator overhead.
    constexpr size_t kHeadroomBytes = 1024ULL * 1024 * 1024;
    size_t budget = 0;
    if (working_set_bytes > 0) {
        budget = (working_set_bytes / 100u) * 88u;
    }
    if (host_memory_bytes > 0) {
        const size_t host_budget = static_cast<size_t>((host_memory_bytes / 16u) * 13u);
        budget = budget > 0 ? std::min(budget, host_budget) : host_budget;
    }
    if (budget == 0) {
        return false;
    }
    return weight_bytes + kHeadroomBytes > budget;
}

EncodedTextPair encode_streaming(const char* path,
                                 std::span<const uint32_t> positive_ids,
                                 std::optional<std::span<const uint32_t>> negative_ids) {
    const int fd = open_text_encoder_fd(path);
    SafetensorsHeaderSummary header;
    try {
        header = inspect_safetensors_header(fd, path);
    } catch (...) {
        ::close(fd);
        throw;
    }
    return run_streaming_from_fd(fd, path, header.embed_meta, positive_ids, negative_ids);
}

EncodedTextPair encode_text_file(const char* path,
                                 std::span<const uint32_t> positive_ids,
                                 std::optional<std::span<const uint32_t>> negative_ids) {
    const int fd = open_text_encoder_fd(path);
    SafetensorsHeaderSummary header;
    try {
        header = inspect_safetensors_header(fd, path);
    } catch (...) {
        ::close(fd);
        throw;
    }
    if (should_stream_text_encoder(header.text_weight_bytes, query_working_set_bytes(), host_memory_bytes())) {
        return run_streaming_from_fd(fd, path, header.embed_meta, positive_ids, negative_ids);
    }
    ::close(fd);

    // Full-resident path on 32 GiB+ hosts: unchanged mx::load_safetensors(path).
    auto [raw_tensors, metadata] = mx::load_safetensors(std::string(path));
    (void)metadata;
    Weights w;
    for (auto& [name, tensor] : raw_tensors) {
        if (name.starts_with(kTextRoot)) {
            w.tensors.emplace(name, std::move(tensor));
        }
    }
    raw_tensors.clear();

    EncodedTextPair out;
    out.positive = encode(w, positive_ids);
    if (negative_ids) {
        const bool identical = negative_ids->size() == positive_ids.size() &&
            std::equal(positive_ids.begin(), positive_ids.end(), negative_ids->begin());
        if (identical) {
            out.negative.emplace(out.positive);
            mx::eval(out.positive);
        } else {
            out.negative.emplace(encode(w, *negative_ids));
            mx::eval(out.positive, *out.negative);
        }
    } else {
        mx::eval(out.positive);
    }
    return out;
}

} // namespace vf::moss
