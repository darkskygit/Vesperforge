// Parity suite for the load-time converters in native/quant_repack.hpp, driven through the
// C ABI in native/mlx_ffi.cpp. Synthetic AWQ, GPTQ, FP8 and FP4 tensors come from a fixed
// seed. The host packs the same codes in MLX order and decodes the reference weights in F32.
// Build with MLX 0.32.5:
//   c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" tests/native_quant_repack.cpp native/mlx_ffi.cpp \
//     -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//     -framework Metal -framework Foundation -framework Accelerate \
//     -o target/native_quant_repack
//   target/native_quant_repack
#include "quant_repack.hpp"

#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

extern "C" {
void* vf_quant_batch_new() noexcept;
void vf_quant_batch_free(void* batch) noexcept;
int vf_quant_save(void* batch, const char* path, char* error, size_t capacity) noexcept;
int vf_quant_stage(void* batch, const char* name, int dtype, const int64_t* shape, size_t ndim,
                   uint8_t** data, char* error, size_t capacity) noexcept;
int vf_quant_awq(void* batch, const char* prefix, const char* output, int bits, int group_size,
                 bool gemv, char* error, size_t capacity) noexcept;
int vf_quant_gptq(void* batch, const char* prefix, const char* output, int bits, bool v2,
                  int dense_group, int dense_bits, bool* contiguous, char* error,
                  size_t capacity) noexcept;
int vf_quant_fp8(void* batch, const char* prefix, const char* output, int block_n, int block_k,
                 int group_size, int bits, char* error, size_t capacity) noexcept;
int vf_quant_fp4(void* batch, const char* prefix, const char* output, float global_scale,
                 char* error, size_t capacity) noexcept;
}

namespace {
using namespace vf;

constexpr int code_u8 = 0, code_i32 = 2, code_f16 = 4, code_bf16 = 5, code_f32 = 6;

struct Random {
    uint64_t state;
    uint32_t next() {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>(state >> 33);
    }
};

uint16_t bf16_bits(float value) {
    // Round to nearest even, the conversion MLX uses for finite values.
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

float bf16_value(uint16_t bits) {
    return std::bit_cast<float>(uint32_t(bits) << 16);
}

uint16_t f16_bits(float value) {
    return std::bit_cast<uint16_t>(static_cast<_Float16>(value));
}

float f16_value(uint16_t bits) {
    return static_cast<float>(std::bit_cast<_Float16>(bits));
}

struct Batch {
    void* handle = vf_quant_batch_new();
    ~Batch() { vf_quant_batch_free(handle); }

    template<class T>
    void stage(const std::string& name, int code, std::vector<int64_t> shape, const std::vector<T>& data) {
        uint8_t* out = nullptr;
        char error[256] = {};
        if (vf_quant_stage(handle, name.c_str(), code, shape.data(), shape.size(), &out, error, sizeof error)) {
            throw std::runtime_error(error);
        }
        std::memcpy(out, data.data(), data.size() * sizeof(T));
    }

    const Array& out(const std::string& name) const {
        return static_cast<TensorBatch*>(handle)->tensors.at(name);
    }
};

void check(int status, const char* error) {
    if (status != 0) {
        throw std::runtime_error(error);
    }
}

bool same_bits(const Array& a, const Array& b) {
    return a.shape() == b.shape() && a.dtype() == b.dtype() &&
        mx::array_equal(mx::view(a, mx::uint8), mx::view(b, mx::uint8)).item<bool>();
}

template<class T>
Array host(const std::vector<T>& data, mx::Shape shape, mx::Dtype dtype) {
    auto array = quant_repack::host_array(shape, dtype);
    std::memcpy(array.data<uint8_t>(), data.data(), data.size() * sizeof(T));
    return array;
}

// Codes, scales and zero points of one synthetic affine projection, in [N, K] order.
struct Affine {
    int n, k, group, bits;
    bool bf16_scales;
    std::vector<uint32_t> codes;   // [N, K]
    std::vector<uint32_t> zeros;   // [G, N]
    std::vector<uint16_t> scales;  // [G, N], BF16 or F16 bits

    Affine(int n_, int k_, int group_, int bits_, bool bf16, bool power_two_zeros, uint64_t seed)
        : n(n_), k(k_), group(group_), bits(bits_), bf16_scales(bf16) {
        Random random{seed};
        const uint32_t mask = (1u << bits) - 1;
        codes.resize(size_t(n) * k);
        for (auto& code : codes) code = random.next() & mask;
        const int groups = k / group;
        zeros.resize(size_t(groups) * n);
        scales.resize(size_t(groups) * n);
        const uint32_t powers[] = {0, 1, 2, 4, 8};
        for (size_t i = 0; i < zeros.size(); ++i) {
            zeros[i] = power_two_zeros ? powers[random.next() % 5] & mask : random.next() & mask;
            const float scale = 0.001f + float(random.next() % 1000) * 3.7e-5f;
            scales[i] = bf16 ? bf16_bits(scale) : f16_bits(scale);
        }
    }

    float scale(int g, int row) const {
        const auto bits = scales[size_t(g) * n + row];
        return bf16_scales ? bf16_value(bits) : f16_value(bits);
    }

    // The MLX words, BF16 scales and biases that a lossless repack must produce.
    Array mlx_weight() const {
        const int per = 32 / bits;
        std::vector<uint32_t> words(size_t(n) * k / per, 0);
        for (int row = 0; row < n; ++row)
            for (int col = 0; col < k; ++col)
                words[(size_t(row) * k + col) / per] |= codes[size_t(row) * k + col] << ((col % per) * bits);
        return host(words, {n, k * bits / 32}, mx::uint32);
    }

    std::pair<Array, Array> mlx_offsets() const {
        const int groups = k / group;
        std::vector<uint16_t> s(size_t(n) * groups), b(s.size());
        for (int row = 0; row < n; ++row)
            for (int g = 0; g < groups; ++g) {
                const float scale = this->scale(g, row);
                s[size_t(row) * groups + g] = bf16_bits(scale);
                b[size_t(row) * groups + g] = bf16_bits(-scale * float(zeros[size_t(g) * n + row]));
            }
        return {host(s, {n, groups}, mx::bfloat16), host(b, {n, groups}, mx::bfloat16)};
    }

    // Reference weight s * (q - z) in F32, rounded once to BF16.
    Array dense(const std::vector<int>& g_idx) const {
        std::vector<uint16_t> out(size_t(n) * k);
        for (int row = 0; row < n; ++row)
            for (int col = 0; col < k; ++col) {
                const int g = g_idx[col];
                const float value = scale(g, row) *
                    (float(codes[size_t(row) * k + col]) - float(zeros[size_t(g) * n + row]));
                out[size_t(row) * k + col] = bf16_bits(value);
            }
        return host(out, {n, k}, mx::bfloat16);
    }
};

std::vector<int> contiguous_groups(int k, int group) {
    std::vector<int> g(k);
    for (int i = 0; i < k; ++i) g[i] = i / group;
    return g;
}

bool awq_case(int n, int k, int group, bool bf16, bool power_two_zeros) {
    const Affine a(n, k, group, 4, bf16, power_two_zeros, 0x5eed0000u + n + k + group);
    constexpr int slot[8] = {0, 4, 1, 5, 2, 6, 3, 7};  // logical column -> nibble slot
    std::vector<int32_t> qweight(size_t(k) * n / 8, 0), qzeros(size_t(k / group) * n / 8, 0);
    for (int col = 0; col < k; ++col)
        for (int row = 0; row < n; ++row)
            qweight[size_t(col) * (n / 8) + row / 8] |=
                int32_t(a.codes[size_t(row) * k + col] << (4 * slot[row % 8]));
    for (int g = 0; g < k / group; ++g)
        for (int row = 0; row < n; ++row)
            qzeros[size_t(g) * (n / 8) + row / 8] |= int32_t(a.zeros[size_t(g) * n + row] << (4 * slot[row % 8]));
    Batch batch;
    batch.stage("p.qweight", code_i32, {k, n / 8}, qweight);
    batch.stage("p.qzeros", code_i32, {k / group, n / 8}, qzeros);
    batch.stage("p.scales", bf16 ? code_bf16 : code_f16, {k / group, n}, a.scales);
    char error[256] = {};
    check(vf_quant_awq(batch.handle, "p", "o", 4, group, false, error, sizeof error), error);
    const auto [scales, biases] = a.mlx_offsets();
    bool ok = same_bits(batch.out("o.weight"), a.mlx_weight()) &&
        same_bits(batch.out("o.scales"), scales) && same_bits(batch.out("o.biases"), biases);
    if (bf16 && power_two_zeros) {
        const auto dense = mx::dequantize(batch.out("o.weight"), batch.out("o.scales"),
                                          batch.out("o.biases"), group, 4);
        ok = ok && same_bits(dense, a.dense(contiguous_groups(k, group)));
    }
    return ok;
}

// AutoAWQ GEMV: qweight [N, K / 8] with 8 consecutive inputs per word, scales [N, G] padded
// to 8 groups per qzeros word, and zero point g of row n at bit 4 * (g % 8).
bool awq_gemv_case(int n, int k, int group) {
    const Affine a(n, k, group, 4, false, false, 0xa3a3u + k + group);
    const int groups = k / group;
    const int padded = (groups + 7) / 8 * 8;
    std::vector<int32_t> qweight(size_t(n) * k / 8, 0), qzeros(size_t(n) * padded / 8, 0);
    std::vector<uint16_t> scales(size_t(n) * padded, f16_bits(1.0f));
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < k; ++col)
            qweight[(size_t(row) * k + col) / 8] |= int32_t(a.codes[size_t(row) * k + col] << (4 * (col % 8)));
        for (int g = 0; g < groups; ++g) {
            qzeros[size_t(row) * (padded / 8) + g / 8] |= int32_t(a.zeros[size_t(g) * n + row] << (4 * (g % 8)));
            scales[size_t(row) * padded + g] = a.scales[size_t(g) * n + row];
        }
    }
    Batch batch;
    batch.stage("p.qweight", code_i32, {n, k / 8}, qweight);
    batch.stage("p.qzeros", code_i32, {n, padded / 8}, qzeros);
    batch.stage("p.scales", code_f16, {n, padded}, scales);
    char error[256] = {};
    check(vf_quant_awq(batch.handle, "p", "o", 4, group, true, error, sizeof error), error);
    const auto [s, b] = a.mlx_offsets();
    return same_bits(batch.out("o.weight"), a.mlx_weight()) && same_bits(batch.out("o.scales"), s) &&
        same_bits(batch.out("o.biases"), b);
}

std::vector<int32_t> gptq_qweight(const Affine& a) {
    const int per = 32 / a.bits;
    std::vector<int32_t> q(size_t(a.k / per) * a.n, 0);
    for (int col = 0; col < a.k; ++col)
        for (int row = 0; row < a.n; ++row)
            q[size_t(col / per) * a.n + row] |= int32_t(a.codes[size_t(row) * a.k + col] << ((col % per) * a.bits));
    return q;
}

std::vector<int32_t> gptq_qzeros(const Affine& a, bool v2) {
    const int per = 32 / a.bits;
    const uint32_t mask = (1u << a.bits) - 1;
    std::vector<int32_t> z(size_t(a.k / a.group) * (a.n / per), 0);
    for (int g = 0; g < a.k / a.group; ++g)
        for (int row = 0; row < a.n; ++row) {
            const uint32_t stored = (a.zeros[size_t(g) * a.n + row] - (v2 ? 0u : 1u)) & mask;
            z[size_t(g) * (a.n / per) + row / per] |= int32_t(stored << ((row % per) * a.bits));
        }
    return z;
}

bool gptq_case(int n, int k, int group, int bits, bool v2, bool act_order) {
    const Affine a(n, k, group, bits, true, true, 0x9e3779b9u + bits * 31 + k + v2);
    auto g_idx = contiguous_groups(k, group);
    if (act_order) {
        Random random{0x1234u + k};
        for (int i = k - 1; i > 0; --i) std::swap(g_idx[i], g_idx[random.next() % (i + 1)]);
    }
    Batch batch;
    batch.stage("p.qweight", code_i32, {k * bits / 32, n}, gptq_qweight(a));
    batch.stage("p.qzeros", code_i32, {k / group, n * bits / 32}, gptq_qzeros(a, v2));
    batch.stage("p.scales", code_bf16, {k / group, n}, a.scales);
    batch.stage("p.g_idx", code_i32, {k}, g_idx);
    char error[256] = {};
    bool contiguous = false;
    check(vf_quant_gptq(batch.handle, "p", "o", bits, v2, 0, 0, &contiguous, error, sizeof error), error);
    if (act_order) {
        return !contiguous && same_bits(batch.out("o.weight"), a.dense(g_idx));
    }
    const auto [scales, biases] = a.mlx_offsets();
    const auto dense = mx::dequantize(batch.out("o.weight"), batch.out("o.scales"),
                                      batch.out("o.biases"), group, bits);
    return contiguous && same_bits(batch.out("o.weight"), a.mlx_weight()) &&
        same_bits(batch.out("o.scales"), scales) && same_bits(batch.out("o.biases"), biases) &&
        same_bits(dense, a.dense(g_idx));
}

// FP8 with block, channel or tensor scales against `from_fp8(w, float32) * scale`.
bool fp8_case(int experts, int n, int k, int scale_rows, int scale_cols, int block_n, int block_k,
              int requant_bits) {
    Random random{0xf8f8u + n * 7 + k + scale_rows};
    const size_t count = size_t(experts) * n * k;
    std::vector<uint8_t> codes(count);
    for (auto& code : codes) {
        code = static_cast<uint8_t>(random.next());
        if ((code & 0x7f) == 0x7f) code ^= 1;  // skip NaN codes
    }
    std::vector<float> scale(size_t(experts) * scale_rows * scale_cols);
    for (auto& value : scale) value = 0.0005f + float(random.next() % 4096) * 1.3e-6f;
    mx::Shape weight_shape = experts > 1 ? mx::Shape{experts, n, k} : mx::Shape{n, k};
    mx::Shape scale_shape = experts > 1 ? mx::Shape{experts, scale_rows, scale_cols}
                                        : mx::Shape{scale_rows, scale_cols};
    Batch batch;
    std::vector<int64_t> ws(weight_shape.begin(), weight_shape.end());
    std::vector<int64_t> ss(scale_shape.begin(), scale_shape.end());
    batch.stage("p.weight", code_u8, ws, codes);
    batch.stage("p.weight_scale", code_f32, ss, scale);
    char error[256] = {};
    check(vf_quant_fp8(batch.handle, "p", "o", block_n, block_k, requant_bits ? 64 : 0,
                       requant_bits, error, sizeof error), error);
    // Expand the scale to every element and multiply in F32 like the stock graph.
    std::vector<float> wide(count);
    const int bn = scale_rows == 1 && scale_cols == 1 ? n : (scale_cols == 1 ? 1 : block_n);
    const int bk = scale_cols == 1 ? k : block_k;
    for (int e = 0; e < experts; ++e)
        for (int row = 0; row < n; ++row)
            for (int col = 0; col < k; ++col)
                wide[(size_t(e) * n + row) * k + col] =
                    scale[(size_t(e) * scale_rows + row / bn) * scale_cols + col / bk];
    const auto decoded = mx::from_fp8(host(codes, weight_shape, mx::uint8), mx::float32);
    const auto expected = mx::astype(mx::multiply(decoded, host(wide, weight_shape, mx::float32)),
                                     mx::bfloat16);
    if (requant_bits == 0) {
        return same_bits(batch.out("o.weight"), expected);
    }
    const auto packed = mx::quantize(expected, 64, requant_bits);
    return same_bits(batch.out("o.weight"), packed[0]) &&
        same_bits(batch.out("o.scales"), packed[1]) && same_bits(batch.out("o.biases"), packed[2]);
}

// Hugging Face FP4 bytes keep element 2i in the low nibble. MLX must decode them to the
// E2M1 value times the group scale.
bool fp4_case(const char* mode, int group, bool nvfp4) {
    constexpr float e2m1[16] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6, -0.0f, -0.5f, -1, -1.5f, -2, -3, -4, -6};
    const int n = 48, k = 256;
    Random random{nvfp4 ? 0x4e56u : 0x4d58u};
    std::vector<uint8_t> codes(size_t(n) * k), bytes(size_t(n) * k / 2), scales(size_t(n) * k / group);
    for (auto& code : codes) code = random.next() & 0xf;
    for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = codes[2 * i] | (codes[2 * i + 1] << 4);
    for (auto& scale : scales) scale = nvfp4 ? 0x30 + random.next() % 24 : 120 + random.next() % 12;
    Batch batch;
    batch.stage("p.weight", code_u8, {n, k / 2}, bytes);
    batch.stage("p.scales", code_u8, {n, k / group}, scales);
    char error[256] = {};
    check(vf_quant_fp4(batch.handle, "p", "o", 0.0f, error, sizeof error), error);
    std::vector<uint16_t> expected(size_t(n) * k);
    const auto scale_value = [&](uint8_t bits) {
        if (!nvfp4) return std::ldexp(1.0f, int(bits) - 127);
        const int e = (bits >> 3) & 0xf, m = bits & 7;
        return e == 0 ? float(m) * 0.001953125f : std::ldexp(1.0f + float(m) / 8, e - 7);
    };
    for (int row = 0; row < n; ++row)
        for (int col = 0; col < k; ++col)
            expected[size_t(row) * k + col] = bf16_bits(
                e2m1[codes[size_t(row) * k + col]] * scale_value(scales[size_t(row) * (k / group) + col / group]));
    const auto dense = mx::dequantize(batch.out("o.weight"), batch.out("o.scales"), std::nullopt,
                                      group, 4, mode, std::nullopt, mx::bfloat16);
    return batch.out("o.weight").dtype() == mx::uint32 &&
        same_bits(dense, host(expected, {n, k}, mx::bfloat16));
}

// Hugging Face routed experts stack into MLX `switch_mlp` banks in expert order, and FP16
// tensors become BF16 once at load.
bool expert_banks_and_float16() {
    Weights w;
    std::vector<Array> parts;
    for (int e : {2, 0, 1}) {
        auto part = mx::astype(mx::full({4, 8}, float(e) + 0.25f), mx::float16);
        insert_tensor(w, "l.mlp.experts." + std::to_string(e) + ".up_proj.weight", part);
    }
    insert_tensor(w, "l.mlp.experts.gate_up_proj", mx::zeros({2, 2}, mx::bfloat16));
    stack_expert_banks(w);
    const auto& bank = w.get("l.mlp.switch_mlp.up_proj.weight");
    std::vector<Array> expected;
    for (int e = 0; e < 3; ++e) {
        expected.push_back(mx::astype(mx::full({4, 8}, float(e) + 0.25f), mx::bfloat16));
    }
    bool missing_rejected = false;
    Weights gap;
    insert_tensor(gap, "l.mlp.experts.1.up_proj.weight", mx::zeros({2, 2}, mx::bfloat16));
    try {
        stack_expert_banks(gap);
    } catch (const std::runtime_error&) {
        missing_rejected = true;
    }
    return bank.dtype() == mx::bfloat16 && same_bits(bank, mx::stack(expected, 0)) &&
        !w.has("l.mlp.experts.0.up_proj.weight") && w.has("l.mlp.experts.gate_up_proj") &&
        missing_rejected;
}

// 3D Hugging Face fused expert banks (`experts.gate_up_proj`, `experts.down_proj`), PyTorch
// `[C, 1, 4]` `conv1d.weight` and zero-centered `Qwen3.8-27B` (`dense_27b`) RMSNorms normalize
// cleanly into MLX layout while leaving MLX checkpoints untouched.
bool hf_qwen_layout_normalization() {
    Weights w;
    auto gate = mx::astype(mx::full({2, 4, 8}, 1.5f), mx::bfloat16);
    auto up = mx::astype(mx::full({2, 4, 8}, -2.25f), mx::bfloat16);
    auto fused = mx::concatenate({gate, up}, 1);
    auto down = mx::astype(mx::full({2, 8, 4}, 0.75f), mx::bfloat16);
    auto conv = mx::astype(mx::reshape(mx::arange(0, 24, mx::float32), {6, 1, 4}), mx::bfloat16);
    insert_tensor(w, "language_model.model.layers.0.mlp.experts.gate_up_proj", fused);
    insert_tensor(w, "language_model.model.layers.0.mlp.experts.down_proj", down);
    insert_tensor(w, "language_model.model.layers.0.linear_attn.conv1d.weight", conv);
    insert_tensor(w, "language_model.model.layers.0.input_layernorm.weight", mx::full({8}, 0.125f, mx::bfloat16));
    insert_tensor(w, "language_model.model.layers.0.linear_attn.norm.weight", mx::full({8}, 1.0f, mx::bfloat16));
    insert_tensor(w, "language_model.mtp.pre_fc_norm_embedding.weight", mx::full({8}, -0.25f, mx::bfloat16));
    normalize_qwen_weights(w, true);

    const auto conv_expected = mx::contiguous(mx::transpose(conv, {0, 2, 1}));
    const bool ok =
        !w.has("language_model.model.layers.0.mlp.experts.gate_up_proj") &&
        !w.has("language_model.model.layers.0.mlp.experts.down_proj") &&
        same_bits(w.get("language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight"), gate) &&
        same_bits(w.get("language_model.model.layers.0.mlp.switch_mlp.up_proj.weight"), up) &&
        same_bits(w.get("language_model.model.layers.0.mlp.switch_mlp.down_proj.weight"), down) &&
        same_bits(w.get("language_model.model.layers.0.linear_attn.conv1d.weight"), conv_expected) &&
        same_bits(w.get("language_model.model.layers.0.input_layernorm.weight"), mx::full({8}, 1.125f, mx::bfloat16)) &&
        same_bits(w.get("language_model.model.layers.0.linear_attn.norm.weight"), mx::full({8}, 1.0f, mx::bfloat16)) &&
        same_bits(w.get("language_model.mtp.pre_fc_norm_embedding.weight"), mx::full({8}, 0.75f, mx::bfloat16));
    // Idempotence: a second pass on MLX-normalized weights must be a strict 0-ULP no-op.
    const auto norm_once = w.get("language_model.model.layers.0.input_layernorm.weight");
    normalize_qwen_weights(w, true);
    return ok && same_bits(w.get("language_model.model.layers.0.input_layernorm.weight"), norm_once);
}

// Multi-layer stack_expert_banks (both per-expert stack and 3D fused gate_up_proj split)
// preserves strict 0-ULP bit parity and releases freed staging buffers from MLX Metal cache.
bool stack_expert_banks_clears_cache_zero_ulp() {
    mx::synchronize();
    mx::clear_cache();
    Weights w;
    std::vector<Array> expected_stacked;
    std::vector<Array> expected_gate;
    std::vector<Array> expected_up;
    constexpr int layers = 4;
    constexpr int experts = 4;
    for (int l = 0; l < layers; ++l) {
        const auto p = "language_model.model.layers." + std::to_string(l) + ".mlp.";
        std::vector<Array> per_expert;
        for (int e = 0; e < experts; ++e) {
            auto t = mx::astype(
                mx::add(mx::reshape(mx::arange(64 * 128, mx::float32), {64, 128}),
                        Array(float(l * 16 + e) * 0.125f)),
                mx::bfloat16);
            mx::eval(t);
            per_expert.push_back(t);
            insert_tensor(w, p + "experts." + std::to_string(e) + ".down_proj.weight", std::move(t));
        }
        auto ref_stack = mx::stack(per_expert, 0);
        mx::eval(ref_stack);
        expected_stacked.push_back(std::move(ref_stack));

        auto gate = mx::astype(mx::full({experts, 64, 128}, float(l) + 0.5f), mx::bfloat16);
        auto up = mx::astype(mx::full({experts, 64, 128}, -float(l) - 0.25f), mx::bfloat16);
        auto fused = mx::concatenate({gate, up}, 1);
        mx::eval({gate, up, fused});
        expected_gate.push_back(std::move(gate));
        expected_up.push_back(std::move(up));
        insert_tensor(w, p + "experts.gate_up_proj", std::move(fused));
    }
    mx::synchronize();
    mx::clear_cache();

    stack_expert_banks(w);
    const size_t cached_after = mx::get_cache_memory();

    bool ok = cached_after == 0;
    for (int l = 0; l < layers; ++l) {
        const auto p = "language_model.model.layers." + std::to_string(l) + ".mlp.";
        ok = ok && !w.has(p + "experts.0.down_proj.weight") &&
            !w.has(p + "experts.gate_up_proj") &&
            same_bits(w.get(p + "switch_mlp.down_proj.weight"), expected_stacked[l]) &&
            same_bits(w.get(p + "switch_mlp.gate_proj.weight"), expected_gate[l]) &&
            same_bits(w.get(p + "switch_mlp.up_proj.weight"), expected_up[l]);
    }
    return ok;
}

struct SaveDirectory {
    std::filesystem::path path;

    SaveDirectory() {
        auto pattern = (std::filesystem::temp_directory_path() / "vf-quant-save-XXXXXX").string();
        if (!::mkdtemp(pattern.data())) {
            throw std::runtime_error("could not create SafeTensors test directory");
        }
        path = pattern;
    }

    ~SaveDirectory() {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }
};

bool vf_quant_save_nocache_bit_parity() {
    const SaveDirectory dir;
    const auto path = dir.path / "converted.safetensors";
    Batch batch;
    auto& tensors = static_cast<TensorBatch*>(batch.handle)->tensors;
    tensors.emplace("bf16", host<uint16_t>({0x8000, 0x7fc1, 0x3f80}, {3}, mx::bfloat16));
    tensors.emplace("f16", host<uint16_t>({0x8000, 0x7e01, 0x3c00}, {3}, mx::float16));
    tensors.emplace("f32", host<uint32_t>({0x80000000, 0x7fc00001}, {2}, mx::float32));
    tensors.emplace("u32", host<uint32_t>({0x80000000, 0xfedcba98}, {2}, mx::uint32));
    tensors.emplace("i32", host<int32_t>({-1234567, 42}, {2}, mx::int32));
    tensors.emplace("nvfp4.global_scale", mx::array(0.125f));
    tensors.emplace("empty", mx::zeros({0}, mx::float32));
    auto large = std::vector<uint8_t>((4u << 20) + 29);
    for (size_t i = 0; i < large.size(); ++i) {
        large[i] = static_cast<uint8_t>(i * 37 + i / 16384);
    }
    tensors.emplace("u8", host(large, {static_cast<int>(large.size())}, mx::uint8));
    auto view = mx::transpose(host<int32_t>({1, 2, 3, 4, 5, 6}, {2, 3}, mx::int32));
    mx::eval(view);
    if (view.flags().row_contiguous) return false;
    tensors.emplace("transposed", view);
    auto strided = mx::slice(host<int32_t>({1, 2, 3, 4, 5, 6}, {6}, mx::int32), {0}, {6}, {2});
    if (strided.is_available()) return false;
    tensors.emplace("strided", strided);
    auto expected = tensors;
    expected.at("strided") = host<int32_t>({1, 3, 5}, {3}, mx::int32);
    expected.at("transposed") = host<int32_t>({1, 4, 2, 5, 3, 6}, {3, 2}, mx::int32);

    char error[256] = {};
    check(vf_quant_save(batch.handle, path.c_str(), error, sizeof error), error);
    auto [saved, meta] = mx::load_safetensors(path.string(), mx::Device::cpu);
    if (!meta.empty() || saved.size() != expected.size()) return false;
    for (const auto& [name, tensor] : expected) {
        auto& loaded = saved.at(name);
        if (loaded.shape() != tensor.shape() || loaded.dtype() != tensor.dtype()) return false;
        mx::eval(loaded, tensor);
        if (tensor.nbytes() &&
            std::memcmp(loaded.data<const char>(), tensor.data<const char>(), tensor.nbytes()) != 0) {
            return false;
        }
    }
    return !std::filesystem::exists(path.string() + ".part");
}

bool vf_quant_save_error_leaves_no_partial_file() {
    const SaveDirectory dir;
    const auto path = dir.path / "occupied.safetensors";
    std::filesystem::create_directory(path);
    Batch batch;
    static_cast<TensorBatch*>(batch.handle)->tensors.emplace("tensor", mx::array(1.0f));

    char error[256] = {};
    return vf_quant_save(batch.handle, path.c_str(), error, sizeof error) != 0 &&
           std::string_view(error).starts_with("rename ") &&
           std::filesystem::is_directory(path) &&
           !std::filesystem::exists(path.string() + ".part");
}

bool vf_quant_save_handles_empty_batch_and_invalid_paths() {
    const SaveDirectory dir;
    Batch batch;
    const auto missing = dir.path / "missing" / "converted.safetensors";
    char error[256] = {};
    if (vf_quant_save(batch.handle, "", error, sizeof error) == 0 ||
        std::filesystem::exists(".part")) {
        return false;
    }
    if (vf_quant_save(batch.handle, missing.c_str(), error, sizeof error) == 0 ||
        std::filesystem::exists(missing) || std::filesystem::exists(missing.string() + ".part")) {
        return false;
    }
    const auto empty = dir.path / "empty.safetensors";
    check(vf_quant_save(batch.handle, empty.c_str(), error, sizeof error), error);
    auto [saved, meta] = mx::load_safetensors(empty.string(), mx::Device::cpu);
    return saved.empty() && meta.empty() && !std::filesystem::exists(empty.string() + ".part");
}

int failures = 0;

void report(const std::string& name, bool passed) {
    std::printf("%-58s %s\n", name.c_str(), passed ? "0 ULP" : "FAIL");
    failures += !passed;
}
} // namespace

int main() {
    try {
        mx::set_default_device(mx::Device::gpu);
        report("vf_quant_save_nocache_bit_parity", vf_quant_save_nocache_bit_parity());
        report("vf_quant_save_error_leaves_no_partial_file", vf_quant_save_error_leaves_no_partial_file());
        report("vf_quant_save_handles_empty_batch_and_invalid_paths",
               vf_quant_save_handles_empty_batch_and_invalid_paths());
        for (int group : {32, 64, 128}) {
            const auto g = std::to_string(group);
            report("awq gemm bf16 scales power-two zeros g" + g, awq_case(64, 512, group, true, true));
            report("awq gemm f16 scales any zeros g" + g + " (params rounded once)",
                   awq_case(72, 256, group, false, false));
            report("awq gemv padded f16 scales any zeros g" + g, awq_gemv_case(40, 512, group));
        }
        for (int bits : {2, 4, 8}) {
            for (bool v2 : {false, true}) {
                const auto name = "gptq " + std::string(v2 ? "v2" : "v1") + " " + std::to_string(bits) + "-bit";
                report(name + " ordered groups g64", gptq_case(64, 512, 64, bits, v2, false));
                report(name + " activation order g32 (dense bf16)", gptq_case(32, 256, 32, bits, v2, true));
            }
        }
        report("fp8 128x128 blocks, ragged 200x300", fp8_case(1, 200, 300, 2, 3, 128, 128, 0));
        report("fp8 channel scales [N, 1]", fp8_case(1, 96, 256, 96, 1, 0, 0, 0));
        report("fp8 tensor scale [1, 1]", fp8_case(1, 64, 128, 1, 1, 0, 0, 0));
        report("fp8 3-expert 128x128 blocks", fp8_case(3, 256, 384, 2, 3, 128, 128, 0));
        report("fp8 blocks to affine q8 g64", fp8_case(1, 256, 512, 2, 4, 128, 128, 8));
        report("fp8 experts to affine q4 g64", fp8_case(2, 128, 256, 1, 2, 128, 128, 4));
        report("hugging face expert banks and float16 ingest", expert_banks_and_float16());
        report("hf 3d experts, conv1d [C,1,4], and dense27b norms", hf_qwen_layout_normalization());
        report("stack_expert_banks clears cache with 0-ULP parity", stack_expert_banks_clears_cache_zero_ulp());
        report("mxfp4 byte view (E8M0 scales, g32)", fp4_case("mxfp4", 32, false));
        report("nvfp4 byte view (E4M3 scales, g16)", fp4_case("nvfp4", 16, true));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "native_quant_repack: %s\n", error.what());
        return 2;
    }
    std::printf("%s\n", failures == 0 ? "all quant repack cases passed" : "quant repack cases failed");
    return failures == 0 ? 0 : 1;
}
