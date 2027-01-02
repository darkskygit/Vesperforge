// clang++ -std=c++20 -Werror tests/native_moss_text.cpp native/moss_text.cpp
#include "moss.hpp"
#include "metal_kernel.hpp"
#include "moss_text_fixture.hpp"

#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace mx = mlx::core;
using vf::Array;
using vf::Weights;

namespace {

int failures = 0;

void check(bool ok, const char* name) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", name);
        ++failures;
    } else {
        std::printf("PASS: %s\n", name);
    }
}

void test_should_stream_budget() {
    constexpr size_t gib = 1024ULL * 1024 * 1024;
    const size_t moss_te_bytes = static_cast<size_t>(15.63 * static_cast<double>(gib));

    check(vf::moss::should_stream_text_encoder(moss_te_bytes, 12 * gib, 16 * gib),
          "moss_te_streams_on_16g_host");
    check(vf::moss::should_stream_text_encoder(moss_te_bytes, 17 * gib, 24 * gib),
          "moss_te_streams_on_24g_host");
    check(!vf::moss::should_stream_text_encoder(moss_te_bytes, 24 * gib, 32 * gib),
          "moss_te_resident_on_32g_host");
    check(!vf::moss::should_stream_text_encoder(moss_te_bytes, 48 * gib, 64 * gib),
          "moss_te_resident_on_64g_host");
    check(!vf::moss::should_stream_text_encoder(moss_te_bytes, 0, 0),
          "moss_te_resident_when_budget_unknown");

    // ResidentDiT accounting: 0 preserves original decision. A 5-9.5 GiB resident DiT tips 32G
    // into streaming while leaving 64G and 256G full-resident.
    const size_t dit_w8a8_bytes = 5 * gib;
    const size_t dit_bf16_bytes = static_cast<size_t>(9.5 * static_cast<double>(gib));
    check(!vf::moss::should_stream_text_encoder(moss_te_bytes, 24 * gib, 32 * gib, 0),
          "moss_te_resident_on_32g_with_zero_resident_bytes");
    check(vf::moss::should_stream_text_encoder(moss_te_bytes, 24 * gib, 32 * gib, dit_w8a8_bytes),
          "moss_te_streams_on_32g_with_w8a8_resident_dit");
    check(vf::moss::should_stream_text_encoder(moss_te_bytes, 24 * gib, 32 * gib, dit_bf16_bytes),
          "moss_te_streams_on_32g_with_bf16_resident_dit");
    check(!vf::moss::should_stream_text_encoder(moss_te_bytes, 48 * gib, 64 * gib, dit_bf16_bytes),
          "moss_te_resident_on_64g_with_resident_dit");
    check(!vf::moss::should_stream_text_encoder(moss_te_bytes, 192 * gib, 256 * gib, dit_bf16_bytes),
          "moss_te_resident_on_256g_with_resident_dit");
    check(vf::moss::should_stream_text_encoder(
              moss_te_bytes, 48 * gib, 64 * gib, std::numeric_limits<size_t>::max()),
          "moss_te_streams_on_resident_bytes_overflow");
}

struct ScopedEnv {
    std::string name;
    std::optional<std::string> prev;

    ScopedEnv(const char* key, const char* value) : name(key) {
        if (const char* cur = std::getenv(key)) {
            prev = std::string(cur);
        }
        if (value) {
            setenv(name.c_str(), value, 1);
        } else {
            unsetenv(name.c_str());
        }
    }

    ~ScopedEnv() {
        if (prev) {
            setenv(name.c_str(), prev->c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }

    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;
};

struct ScopedDevice {
    mx::Device prev;
    explicit ScopedDevice(mx::Device dev) : prev(mx::default_device()) {
        mx::set_default_device(dev);
    }
    ~ScopedDevice() {
        mx::set_default_device(prev);
    }
    ScopedDevice(const ScopedDevice&) = delete;
    ScopedDevice& operator=(const ScopedDevice&) = delete;
};

bool memcmp_eq(const Array& a, const Array& b) {
    if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
        return false;
    }
    auto ac = mx::contiguous(a);
    auto bc = mx::contiguous(b);
    mx::eval(ac, bc);
    mx::synchronize();
    return ac.size() == 0 || std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
}

constexpr auto embed_env = "VESPERFORGE_MOSS_TEXT_EMBED_STREAM";
constexpr auto embed_weight = "model.language_model.embed_tokens.weight";
constexpr auto embed_scales = "model.language_model.embed_tokens.scales";
constexpr auto embed_biases = "model.language_model.embed_tokens.biases";
using Prompt = std::span<const uint32_t>;

vf::moss::EncodedTextPair encode_file(
    bool streaming, const std::filesystem::path& path, Prompt pos,
    std::optional<Prompt> neg = std::nullopt) {
    return streaming ? vf::moss::encode_streaming(path.c_str(), pos, neg)
                     : vf::moss::encode_text_file(path.c_str(), pos, neg);
}

void check_embed_error(bool streaming, const std::filesystem::path& path, Prompt pos,
                       std::optional<Prompt> neg, std::string_view expected, const char* label) {
    try {
        (void)encode_file(streaming, path, pos, neg);
        check(false, label);
    } catch (const std::exception& error) {
        const bool matched = !expected.empty() && std::string_view(error.what()).find(expected) !=
            std::string_view::npos;
        if (!matched) {
            std::fprintf(stderr, "Unexpected error: %s\n", error.what());
        }
        check(matched, label);
    }
}

void write_safetensors_header(std::ofstream& out, const std::string& header) {
    for (unsigned int i = 0; i < 8; ++i) {
        out.put(static_cast<char>((static_cast<uint64_t>(header.size()) >> (i * 8)) & 0xff));
    }
    out << header;
}

void write_truncated_embed(const std::filesystem::path& path, bool affine) {
    const std::string header = affine
        ? R"({"model.language_model.embed_tokens.weight":{"dtype":"U32","shape":[2,8],"data_offsets":[0,64]},"model.language_model.embed_tokens.biases":{"dtype":"BF16","shape":[2,1],"data_offsets":[64,68]},"model.language_model.embed_tokens.scales":{"dtype":"BF16","shape":[2,1],"data_offsets":[68,72]}})"
        : R"({"model.language_model.embed_tokens.weight":{"dtype":"BF16","shape":[2,64],"data_offsets":[0,256]}})";
    std::ofstream out(path, std::ios::binary);
    write_safetensors_header(out, header);
    const std::string payload(affine ? 71 : 255, '\0');
    out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    out.close();
    if (!out) {
        throw std::runtime_error("Cannot write truncated embedding fixture");
    }
}

void test_embed_disk_streaming() {
    auto dir = (std::filesystem::temp_directory_path() / "vf-moss-embed-XXXXXX").string();
    if (!::mkdtemp(dir.data())) {
        throw std::runtime_error("Cannot create embedding fixture directory");
    }
    const std::filesystem::path path(dir);
    const auto file = path / "text.safetensors";
    const auto invalid_file = path / "invalid.safetensors";
    const std::unordered_map<std::string, std::string> metadata = {
        {"note", R"({"model.language_model.embed_tokens.weight":{"dtype":"F32","shape":[1,1],"data_offsets":[0,4]}}\)"},
    };
    const std::array<uint32_t, 6> positive{5, 3, 4, 5, 12, 27};
    const std::array<uint32_t, 4> negative{12, 5, 6, 2};
    const std::array<uint32_t, 1> invalid{32};
    const std::array<uint32_t, 2> valid_for_truncated_fixture{0, 1};
    const Prompt empty;
    const auto fixture = vf::test::make_moss_text_tensors();
    for (const auto dtype : {mx::bfloat16, mx::float16, mx::float32}) {
        for (const bool affine : {false, true}) {
            Weights w;
            w.tensors = fixture;
            auto weight = mx::astype(w.tensors.at(embed_weight), dtype);
            w.tensors.insert_or_assign(embed_weight, weight);
            if (affine) {
                const auto packed = mx::quantize(weight, 64, 4);
                w.tensors.insert_or_assign(embed_weight, packed[0]);
                w.tensors.emplace(embed_scales, packed[1]);
                w.tensors.emplace(embed_biases, packed[2]);
            }
            mx::save_safetensors(file.string(), w.tensors, metadata);
            const auto ref_pos = vf::moss::encode(w, positive);
            const auto ref_neg = vf::moss::encode(w, negative);
            const auto ref_empty = vf::moss::encode(w, empty);
            mx::eval(ref_pos, ref_neg, ref_empty);
            const std::string label = std::string(affine ? "affine_" : "dense_") +
                (dtype == mx::bfloat16 ? "bf16" : (dtype == mx::float16 ? "f16" : "f32"));
            for (const bool streaming : {false, true}) {
                for (const bool enabled : {false, true}) {
                    const ScopedEnv env(embed_env, enabled ? nullptr : "0");
                    const std::string route = label + (streaming ? "_streaming" : "_resident") +
                        (enabled ? "_enabled" : "_disabled");
                    auto verify = [&](Prompt pos, const Array& pos_ref, std::optional<Prompt> neg,
                                      const Array* neg_ref, const char* name) {
                        vf::moss::reset_text_embed_disk_hit_count();
                        const auto out = encode_file(streaming, file, pos, neg);
                        check(vf::moss::text_embed_disk_hit_count() == (enabled ? 1u : 0u) &&
                              memcmp_eq(out.positive, pos_ref) &&
                              out.negative.has_value() == (neg_ref != nullptr) &&
                              (!neg_ref || memcmp_eq(*out.negative, *neg_ref)),
                              (route + name).c_str());
                    };
                    verify(positive, ref_pos, negative, &ref_neg, "_cfg");
                    verify(positive, ref_pos, positive, &ref_pos, "_identical");
                    verify(positive, ref_pos, std::nullopt, nullptr, "_single");
                    verify(empty, ref_empty, negative, &ref_neg, "_empty_pos");
                    verify(positive, ref_pos, empty, &ref_empty, "_empty_neg");
                    verify(empty, ref_empty, empty, &ref_empty, "_both_empty");
                }
            }
        }
    }

    const ScopedEnv env(embed_env, "1");
    for (const bool streaming : {false, true}) {
        check_embed_error(streaming, file, invalid, negative, "token ID out of vocabulary range",
                          "moss_disk_embed_rejects_positive_oov");
        check_embed_error(streaming, file, positive, invalid, "token ID out of vocabulary range",
                          "moss_disk_embed_rejects_negative_oov");
        check_embed_error(streaming, path / "missing.safetensors", positive, std::nullopt,
                          "Cannot open MOSS text encoder", "moss_disk_embed_rejects_missing_path");
        for (const bool affine : {false, true}) {
            write_truncated_embed(invalid_file, affine);
            check_embed_error(streaming, invalid_file, valid_for_truncated_fixture, std::nullopt,
                              "Invalid MOSS text encoder embed_tokens bounds",
                              affine ? "moss_disk_embed_rejects_affine_scales_bounds"
                                     : "moss_disk_embed_rejects_dense_weight_bounds");
        }
    }

    auto tensors = fixture;
    const auto packed4 = mx::quantize(tensors.at(embed_weight), 64, 4);
    tensors.insert_or_assign(embed_weight, packed4[0]);
    tensors.emplace(embed_scales, packed4[1]);
    tensors.emplace(embed_biases, packed4[2]);
    tensors.emplace("model.language_model.embed_tokens.comfy_quant", mx::zeros({1}, mx::uint8));
    mx::save_safetensors(file.string(), tensors);
    Weights w;
    w.tensors = tensors;
    const auto ref = vf::moss::encode(w, positive);
    for (const bool streaming : {false, true}) {
        vf::moss::reset_text_embed_disk_hit_count();
        const auto out = encode_file(streaming, file, positive);
        check(memcmp_eq(out.positive, ref) && vf::moss::text_embed_disk_hit_count() == 0,
              "moss_disk_embed_falls_back_with_comfy_quant");
    }

    tensors.erase("model.language_model.embed_tokens.comfy_quant");
    const auto packed8 = mx::quantize(fixture.at(embed_weight), 64, 8);
    tensors.insert_or_assign(embed_weight, packed8[0]);
    tensors.insert_or_assign(embed_scales, packed8[1]);
    tensors.insert_or_assign(embed_biases, packed8[2]);
    mx::save_safetensors(file.string(), tensors);
    for (const bool streaming : {false, true}) {
        vf::moss::reset_text_embed_disk_hit_count();
        // The stock text encoder uses a fixed 4-bit default and rejects this layout.
        check_embed_error(streaming, file, positive, std::nullopt, "[dequantize] Shape of scales and biases does not match the matrix",
                          "moss_non_q4_geometry_uses_stock_dequantize");
        check(vf::moss::text_embed_disk_hit_count() == 0, "moss_non_q4_geometry_skips_disk_embed");
    }

    const auto packed_g32 = mx::quantize(fixture.at(embed_weight), 32, 8);
    tensors.insert_or_assign(embed_weight, packed_g32[0]);
    tensors.insert_or_assign(embed_scales, packed_g32[1]);
    tensors.insert_or_assign(embed_biases, packed_g32[2]);
    mx::save_safetensors(file.string(), tensors);
    for (const bool streaming : {false, true}) {
        vf::moss::reset_text_embed_disk_hit_count();
        const auto stock = [&] {
            const ScopedEnv disabled(embed_env, "0");
            return encode_file(streaming, file, empty);
        }();
        const auto guarded = encode_file(streaming, file, empty);
        // Both layouts have eight packed words per scale. Only the encoder norm
        // exposes the mismatch between this fixture and the inferred Q4 width.
        check(stock.positive.shape() == mx::Shape{0, 128} &&
              memcmp_eq(guarded.positive, stock.positive) &&
              vf::moss::text_embed_disk_hit_count() == 0,
              "moss_g32_q8_geometry_uses_stock_embedding");
    }

    std::filesystem::remove_all(path);
}

void test_embed_header_fields_and_escaped_layer_budget() {
    auto dir = (std::filesystem::temp_directory_path() / "vf-moss-embed-json-XXXXXX").string();
    if (!::mkdtemp(dir.data())) {
        throw std::runtime_error("Cannot create embedding header fixture directory");
    }
    const auto path = std::filesystem::path(dir) / "text.safetensors";
    constexpr std::string_view escaped_layer = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight";
    size_t trunk_bytes = 0;
    size_t escaped_layer_bytes = 0;
    const std::array<uint32_t, 4> ids{5, 3, 4, 5};
    Array reference(0.0f);
    {
        Weights w;
        w.tensors = vf::test::make_moss_text_tensors();
        // Give the decoy clearly different BF16 contents at offset zero.
        w.tensors.insert_or_assign("lm_head.weight", mx::full({32, 64}, 42.0f, mx::bfloat16));
        std::vector<std::pair<std::string, Array>> ordered;
        ordered.emplace_back("lm_head.weight", w.tensors.at("lm_head.weight"));
        ordered.emplace_back(embed_weight, w.tensors.at(embed_weight));
        for (const auto& [key, value] : w.tensors) {
            if (key != "lm_head.weight" && key != embed_weight) {
                ordered.emplace_back(key, value);
                trunk_bytes += value.nbytes();
            }
        }
        std::string header = "{";
        size_t offset = 0;
        for (const auto& [key, value] : ordered) {
            if (offset != 0) header += ',';
            header += '"';
            if (key == escaped_layer) {
                header += R"(\u006d)";
                header += key.substr(1);
                escaped_layer_bytes = value.nbytes();
            } else {
                header += key;
            }
            header += "\":{";
            if (key == embed_weight) {
                header += R"("extra":{"data_offsets":[0,4096]},)";
            }
            header += R"("dtype":"BF16","shape":[)";
            for (size_t i = 0; i < value.ndim(); ++i) {
                if (i != 0) header += ',';
                header += std::to_string(value.shape(i));
            }
            header += "],\"data_offsets\":[" + std::to_string(offset);
            offset += value.nbytes();
            header += ',' + std::to_string(offset) + "]}";
        }
        header += '}';
        std::ofstream out(path, std::ios::binary);
        write_safetensors_header(out, header);
        for (const auto& [key, value] : ordered) {
            auto flat = mx::contiguous(value);
            mx::eval(flat);
            out.write(flat.data<char>(), static_cast<std::streamsize>(flat.nbytes()));
        }
        out.close();
        if (!out) {
            throw std::runtime_error("Cannot write embedding header fixture");
        }
        reference = vf::moss::encode(w, ids);
        mx::eval(reference);
    }
    const ScopedEnv enabled(embed_env, "1");
    auto verify = [&](bool streaming, size_t resident_bytes) {
        mx::synchronize();
        mx::clear_cache();
        const auto baseline = mx::get_active_memory();
        mx::reset_peak_memory();
        vf::moss::reset_text_embed_disk_hit_count();
        const auto out = streaming ? vf::moss::encode_streaming(path.c_str(), ids)
            : vf::moss::encode_text_file(path.c_str(), ids, std::nullopt, resident_bytes);
        check(memcmp_eq(out.positive, reference) && vf::moss::text_embed_disk_hit_count() == 1,
              streaming ? "moss_nested_offsets_use_direct_field_streaming"
                        : "moss_nested_offsets_use_direct_field_encode_file");
        return mx::get_peak_memory() - baseline;
    };
    const size_t working = vf::gpu_working_set_bytes();
    const auto host = vf::moss::host_memory_bytes();
    const size_t host_budget = (host / 16u) * 13u;
    const size_t budget = working ? std::min(working / 100u * 88u, host_budget) : host_budget;
    constexpr size_t gib = 1u << 30;
    const size_t resident_bytes = budget - gib - trunk_bytes + escaped_layer_bytes / 2;
    check(escaped_layer_bytes > 0 &&
          vf::moss::should_stream_text_encoder(trunk_bytes, working, host, resident_bytes) &&
          !vf::moss::should_stream_text_encoder(trunk_bytes - escaped_layer_bytes, working, host, resident_bytes),
          "moss_escaped_layer_bytes_straddle_streaming_threshold");
    const auto resident_peak = verify(false, 0);
    const auto streaming_peak = verify(true, 0);
    const auto auto_peak = verify(false, resident_bytes);
    check(resident_peak > streaming_peak && auto_peak < streaming_peak + (resident_peak - streaming_peak) / 2,
          "moss_escaped_layer_counts_toward_streaming_budget");
    std::filesystem::remove_all(dir);
}

void test_embed_disk_peak_and_budget() {
    auto dir = (std::filesystem::temp_directory_path() / "vf-moss-embed-budget-XXXXXX").string();
    if (!::mkdtemp(dir.data())) {
        throw std::runtime_error("Cannot create embedding budget fixture directory");
    }
    const auto path = std::filesystem::path(dir) / "text.safetensors";
    constexpr size_t embed_bytes = 32u << 20;
    constexpr size_t gib = 1u << 30;
    size_t trunk_bytes = 0;
    {
        auto tensors = vf::test::make_moss_text_tensors();
        tensors.insert_or_assign(embed_weight, mx::zeros({262144, 64}, mx::bfloat16));
        for (const auto& [key, value] : tensors) {
            if (key.starts_with("model.language_model.") && key != embed_weight) {
                trunk_bytes += value.nbytes();
            }
        }
        mx::save_safetensors(path.string(), tensors);
    }
    const size_t working = vf::gpu_working_set_bytes();
    const size_t host_budget = (vf::moss::host_memory_bytes() / 16u) * 13u;
    const size_t budget = working ? std::min(working / 100u * 88u, host_budget) : host_budget;
    const size_t resident_bytes = budget - gib - trunk_bytes;
    check(!vf::moss::should_stream_text_encoder(trunk_bytes, working, vf::moss::host_memory_bytes(),
                                               resident_bytes) &&
          vf::moss::should_stream_text_encoder(trunk_bytes + embed_bytes, working,
                                               vf::moss::host_memory_bytes(), resident_bytes),
          "moss_embedding_bytes_straddle_streaming_threshold");

    const std::array<uint32_t, 3> ids{262143, 3, 4};
    auto peak = [&](bool streaming, bool enabled, size_t resident) {
        const ScopedEnv env(embed_env, enabled ? "1" : "0");
        mx::synchronize();
        mx::clear_cache();
        const auto baseline = mx::get_active_memory();
        mx::reset_peak_memory();
        const auto out = streaming ? vf::moss::encode_streaming(path.c_str(), ids)
            : vf::moss::encode_text_file(path.c_str(), ids, std::nullopt, resident);
        mx::eval(out.positive);
        mx::synchronize();
        if (streaming) {
            check(mx::get_active_memory() - baseline < (1u << 20),
                  "moss_text_streaming_releases_layer_weights");
        }
        return mx::get_peak_memory() - baseline;
    };
    vf::moss::reset_text_embed_disk_hit_count();
    const auto resident_peak = peak(false, true, resident_bytes);
    check(vf::moss::text_embed_disk_hit_count() == 1, "moss_budgeted_resident_reads_embed_rows");
    const auto streaming_peak = peak(true, true, 0);
    const auto stock_peak = peak(false, false, 0);
    std::printf("MOSS peak bytes above baseline: resident %zu, streaming %zu, stock %zu\n",
                resident_peak, streaming_peak, stock_peak);
    check(resident_peak > streaming_peak + embed_bytes / 2,
          "moss_embed_budget_keeps_trunk_resident");
    check(stock_peak >= resident_peak + embed_bytes * 3 / 4,
          "moss_embed_rows_avoid_full_table_peak");
    check(resident_peak < trunk_bytes + embed_bytes / 4,
          "moss_embed_peak_over_trunk_is_small");
    std::filesystem::remove_all(dir);
}

void test_deltanet_rms_norm_silu_gate_0_ulp_and_guards() {
    ScopedDevice gpu(mx::Device::gpu);
    auto stock_ref = [](const Array& x, const Array& z, const Array& nw, float eps) {
        return mx::fast::rms_norm(x, nw, eps) * (z * mx::sigmoid(z));
    };

    const mx::Dtype dtypes[] = {mx::bfloat16, mx::float16, mx::float32};
    for (mx::Dtype dt : dtypes) {
        for (int dim : {16, 64, 96, 128}) {
            const int rows = 11, heads = 32;
            const auto x = mx::astype(
                mx::random::normal({rows, heads, dim}, mx::float32, 0.0f, 0.8f, mx::random::key(2100 + dim)), dt);
            const auto z = mx::astype(
                mx::random::normal({rows, heads, dim}, mx::float32, 0.0f, 3.0f, mx::random::key(2200 + dim)), dt);
            const auto nw = mx::astype(
                mx::abs(mx::random::normal({dim}, mx::float32, 0.0f, 0.4f, mx::random::key(2300 + dim))) +
                    Array(0.25f, mx::float32),
                dt);
            mx::eval(x, z, nw);
            const auto ref = stock_ref(x, z, nw, 1e-6f);

            Array fused_out(0.0f);
            {
                ScopedEnv on("VESPERFORGE_MOSS_TEXT_FUSED", "1");
                vf::moss::reset_deltanet_rms_norm_silu_gate_hit_count();
                fused_out = vf::moss::deltanet_rms_norm_silu_gate(x, z, nw, 1e-6f);
                mx::eval(fused_out);
                check(vf::moss::deltanet_rms_norm_silu_gate_hit_count() == 1,
                      "moss_deltanet_rms_norm_silu_hit_plus_1");
            }
            check(memcmp_eq(fused_out, ref), "moss_deltanet_rms_norm_silu_0_ulp_vs_stock");

            {
                ScopedEnv off("VESPERFORGE_MOSS_TEXT_FUSED", "0");
                vf::moss::reset_deltanet_rms_norm_silu_gate_hit_count();
                const auto off_out = vf::moss::deltanet_rms_norm_silu_gate(x, z, nw, 1e-6f);
                mx::eval(off_out);
                check(vf::moss::deltanet_rms_norm_silu_gate_hit_count() == 0 && memcmp_eq(off_out, ref),
                      "moss_deltanet_rms_norm_silu_env_off_zero_hits_and_0_ulp");
            }
        }
    }

    // Single-row single-head D=16 boundary and qNaN sample parity.
    {
        ScopedEnv on("VESPERFORGE_MOSS_TEXT_FUSED", "1");
        const auto x1 = mx::astype(
            mx::random::normal({1, 1, 16}, mx::float32, 0.0f, 0.8f, mx::random::key(2351)), mx::bfloat16);
        const auto z1 = mx::astype(
            mx::random::normal({1, 1, 16}, mx::float32, 0.0f, 2.0f, mx::random::key(2352)), mx::bfloat16);
        const auto nw1 = mx::full({16}, 1.25f, mx::bfloat16);
        mx::eval(x1, z1, nw1);
        vf::moss::reset_deltanet_rms_norm_silu_gate_hit_count();
        const auto out1 = vf::moss::deltanet_rms_norm_silu_gate(x1, z1, nw1, 1e-6f);
        const auto ref1 = stock_ref(x1, z1, nw1, 1e-6f);
        check(vf::moss::deltanet_rms_norm_silu_gate_hit_count() == 1 && memcmp_eq(out1, ref1),
              "moss_deltanet_rms_norm_silu_1x1x16_boundary_0_ulp");

        std::vector<uint16_t> qnan_bits(static_cast<size_t>(2 * 2 * 64), 0x3f80u);
        qnan_bits[5] = 0x7fc1u;
        const auto x_qnan = mx::view(Array(qnan_bits.data(), {2, 2, 64}, mx::uint16), mx::bfloat16);
        const auto z_qnan = mx::full({2, 2, 64}, 1.0f, mx::bfloat16);
        const auto nw_q = mx::full({64}, 1.25f, mx::bfloat16);
        mx::eval(x_qnan, z_qnan, nw_q);
        vf::moss::reset_deltanet_rms_norm_silu_gate_hit_count();
        const auto out_q = vf::moss::deltanet_rms_norm_silu_gate(x_qnan, z_qnan, nw_q, 1e-6f);
        const auto ref_q = stock_ref(x_qnan, z_qnan, nw_q, 1e-6f);
        check(vf::moss::deltanet_rms_norm_silu_gate_hit_count() == 1 && memcmp_eq(out_q, ref_q),
              "moss_deltanet_rms_norm_silu_qnan_0_ulp");
    }

    // Positive weight with -0.0 input and positive z preserves exact -0.0 sign bit.
    {
        const int rows = 4, heads = 8, dim = 128;
        std::vector<uint16_t> n0(static_cast<size_t>(rows * heads * dim), 0x8000u);
        const auto x_n0 = mx::view(Array(n0.data(), {rows, heads, dim}, mx::uint16), mx::bfloat16);
        const auto z_pos = mx::full({rows, heads, dim}, 2.0f, mx::bfloat16);
        const auto pos_w = mx::full({dim}, 1.5f, mx::bfloat16);
        mx::eval(x_n0, z_pos, pos_w);

        ScopedEnv on("VESPERFORGE_MOSS_TEXT_FUSED", "1");
        vf::moss::reset_deltanet_rms_norm_silu_gate_hit_count();
        const auto fused_n0 = vf::moss::deltanet_rms_norm_silu_gate(x_n0, z_pos, pos_w, 1e-6f);
        const auto ref_n0 = stock_ref(x_n0, z_pos, pos_w, 1e-6f);
        auto fc = mx::contiguous(mx::view(fused_n0, mx::uint16));
        mx::eval(fc);
        mx::synchronize();
        bool has_neg0 = false;
        const auto* p = fc.data<uint16_t>();
        for (size_t i = 0; i < fc.size(); ++i) {
            if (p[i] == 0x8000u) {
                has_neg0 = true;
                break;
            }
        }
        check(vf::moss::deltanet_rms_norm_silu_gate_hit_count() == 1 &&
                  memcmp_eq(fused_n0, ref_n0) && has_neg0,
              "moss_deltanet_rms_norm_silu_neg0_sign_and_0_ulp");
    }

    // Lazy non-contiguous view, unsupported dim, and direct CPU negative cases inside env=1.
    {
        ScopedEnv on("VESPERFORGE_MOSS_TEXT_FUSED", "1");
        const int rows = 6, heads = 8, dim = 64;
        const auto x_ctl = mx::astype(
            mx::random::normal({rows, heads, dim}, mx::float32, 0.0f, 0.5f, mx::random::key(2400)),
            mx::bfloat16);
        const auto x_src = mx::astype(
            mx::random::normal({heads, rows, dim}, mx::float32, 0.0f, 0.5f, mx::random::key(2401)),
            mx::bfloat16);
        const auto z_ok = mx::astype(
            mx::random::normal({rows, heads, dim}, mx::float32, 0.0f, 1.0f, mx::random::key(2402)),
            mx::bfloat16);
        const auto nw = mx::ones({dim}, mx::bfloat16);
        const auto x_f32 = mx::astype(x_ctl, mx::float32);
        const auto z_f32 = mx::astype(z_ok, mx::float32);
        const auto nw_f32 = mx::ones({dim}, mx::float32);
        mx::eval(x_ctl, x_src, z_ok, nw, x_f32, z_f32, nw_f32);
        mx::synchronize();

        vf::moss::reset_deltanet_rms_norm_silu_gate_hit_count();
        const auto ctl_out = vf::moss::deltanet_rms_norm_silu_gate(x_ctl, z_ok, nw, 1e-6f);
        const auto ctl_ref = stock_ref(x_ctl, z_ok, nw, 1e-6f);
        check(vf::moss::deltanet_rms_norm_silu_gate_hit_count() == 1 && memcmp_eq(ctl_out, ctl_ref),
              "moss_deltanet_rms_norm_silu_ctl_hit_plus_1");

        const auto x_nc = mx::transpose(x_src, {1, 0, 2});
        vf::moss::reset_deltanet_rms_norm_silu_gate_hit_count();
        const auto nc_out = vf::moss::deltanet_rms_norm_silu_gate(x_nc, z_ok, nw, 1e-6f);
        const auto nc_ref = stock_ref(x_nc, z_ok, nw, 1e-6f);
        mx::eval(x_nc);
        check(vf::moss::deltanet_rms_norm_silu_gate_hit_count() == 0 && !x_nc.flags().row_contiguous &&
                  memcmp_eq(nc_out, nc_ref),
              "moss_deltanet_rms_norm_silu_lazy_nc_zero_hits_and_0_ulp");

        const auto x_small = mx::ones({rows, heads, 8}, mx::bfloat16);
        const auto z_small = mx::ones({rows, heads, 8}, mx::bfloat16);
        const auto nw_small = mx::ones({8}, mx::bfloat16);
        mx::eval(x_small, z_small, nw_small);
        vf::moss::reset_deltanet_rms_norm_silu_gate_hit_count();
        const auto small_out = vf::moss::deltanet_rms_norm_silu_gate(x_small, z_small, nw_small, 1e-6f);
        const auto small_ref = stock_ref(x_small, z_small, nw_small, 1e-6f);
        check(vf::moss::deltanet_rms_norm_silu_gate_hit_count() == 0 && memcmp_eq(small_out, small_ref),
              "moss_deltanet_rms_norm_silu_small_dim_zero_hits_and_0_ulp");

        {
            ScopedDevice cpu(mx::Device::cpu);
            vf::moss::reset_deltanet_rms_norm_silu_gate_hit_count();
            const auto cpu_bf16 = vf::moss::deltanet_rms_norm_silu_gate(x_ctl, z_ok, nw, 1e-6f);
            const auto ref_bf16 = stock_ref(x_ctl, z_ok, nw, 1e-6f);
            check(vf::moss::deltanet_rms_norm_silu_gate_hit_count() == 0 && memcmp_eq(cpu_bf16, ref_bf16),
                  "moss_deltanet_rms_norm_silu_cpu_bf16_zero_hits_and_0_ulp");

            vf::moss::reset_deltanet_rms_norm_silu_gate_hit_count();
            const auto cpu_f32 = vf::moss::deltanet_rms_norm_silu_gate(x_f32, z_f32, nw_f32, 1e-6f);
            const auto ref_f32 = stock_ref(x_f32, z_f32, nw_f32, 1e-6f);
            check(vf::moss::deltanet_rms_norm_silu_gate_hit_count() == 0 && memcmp_eq(cpu_f32, ref_f32),
                  "moss_deltanet_rms_norm_silu_cpu_f32_zero_hits_and_0_ulp");
        }
    }
}

Array flat_offset_slice(const Array& src, int elem_offset) {
    const int n = static_cast<int>(src.size());
    const auto pad = mx::full({elem_offset}, 7.0f, src.dtype());
    const auto flat = mx::concatenate({pad, mx::reshape(mx::contiguous(src), {n})}, 0);
    mx::eval(flat);
    const auto sliced = mx::slice(flat, {elem_offset}, {elem_offset + n});
    const auto reshaped = mx::reshape(sliced, src.shape());
    mx::eval(reshaped);
    return reshaped;
}

void test_deltanet_conv1d_qkv_prep_and_decay_beta_mechanical() {
    ScopedDevice gpu(mx::Device::gpu);
    constexpr int conv_width = 8192;
    constexpr int value_heads = 32;

    // 1. 1D flat slice with offset() == 4u (and 2u = 4-byte aligned for bf16/f16)
    for (mx::Dtype dt : {mx::bfloat16, mx::float16}) {
        for (int elem_off : {4, 2}) {
            const int rows = 9;
            const auto qkv_base = mx::astype(
                mx::random::normal({rows, conv_width}, mx::float32, 0.0f, 1.2f, mx::random::key(3101 + elem_off)), dt);
            const auto cw_base = mx::astype(
                mx::random::normal({conv_width, 1, 4}, mx::float32, 0.0f, 0.5f, mx::random::key(3102 + elem_off)), dt);
            const auto a_base = mx::astype(
                mx::random::normal({rows, value_heads}, mx::float32, 0.0f, 3.0f, mx::random::key(3103 + elem_off)), dt);
            const auto b_base = mx::astype(
                mx::random::normal({rows, value_heads}, mx::float32, 0.0f, 4.0f, mx::random::key(3104 + elem_off)), dt);
            const auto alog_base = mx::astype(
                mx::random::normal({value_heads}, mx::float32, -2.0f, 0.5f, mx::random::key(3105 + elem_off)), dt);
            const auto dtb_base = mx::astype(
                mx::random::normal({value_heads}, mx::float32, 0.0f, 1.0f, mx::random::key(3106 + elem_off)), dt);

            const auto qkv = flat_offset_slice(qkv_base, elem_off);
            const auto cw = flat_offset_slice(cw_base, elem_off);
            const auto a = flat_offset_slice(a_base, elem_off);
            const auto b = flat_offset_slice(b_base, elem_off);
            const auto alog = flat_offset_slice(alog_base, elem_off);
            const auto dtb = flat_offset_slice(dtb_base, elem_off);

            const size_t expected_off = static_cast<size_t>(elem_off) * mx::size_of(dt);
            check(static_cast<size_t>(qkv.offset()) == expected_off &&
                      static_cast<size_t>(cw.offset()) == expected_off &&
                      static_cast<size_t>(a.offset()) == expected_off &&
                      static_cast<size_t>(b.offset()) == expected_off &&
                      static_cast<size_t>(alog.offset()) == expected_off &&
                      static_cast<size_t>(dtb.offset()) == expected_off &&
                      (elem_off != 2 || static_cast<size_t>(qkv.offset()) == 4u),
                  "moss_deltanet_flat_slice_offset_exact");

            vf::moss::DeltanetQkvPrep ref_prep{Array(0.0f), Array(0.0f), Array(0.0f)};
            std::pair<Array, Array> ref_db{Array(0.0f), Array(0.0f)};
            {
                ScopedEnv off("VESPERFORGE_MOSS_DELTANET_FUSED", "0");
                vf::moss::reset_deltanet_conv1d_qkv_prep_hit_count();
                vf::moss::reset_deltanet_decay_beta_hit_count();
                ref_prep = vf::moss::deltanet_conv1d_qkv_prep(qkv, cw);
                ref_db = vf::moss::deltanet_decay_beta(a, b, alog, dtb);
                mx::eval(ref_prep.q, ref_prep.k, ref_prep.v, ref_db.first, ref_db.second);
                check(vf::moss::deltanet_conv1d_qkv_prep_hit_count() == 0 &&
                          vf::moss::deltanet_decay_beta_hit_count() == 0,
                      "moss_deltanet_flat_slice_env_off_zero_hits");
            }
            {
                ScopedEnv on("VESPERFORGE_MOSS_DELTANET_FUSED", "1");
                vf::moss::reset_deltanet_conv1d_qkv_prep_hit_count();
                vf::moss::reset_deltanet_decay_beta_hit_count();
                const auto fused_prep = vf::moss::deltanet_conv1d_qkv_prep(qkv, cw);
                const auto fused_db = vf::moss::deltanet_decay_beta(a, b, alog, dtb);
                mx::eval(fused_prep.q, fused_prep.k, fused_prep.v, fused_db.first, fused_db.second);
                check(vf::moss::deltanet_conv1d_qkv_prep_hit_count() == 1 &&
                          vf::moss::deltanet_decay_beta_hit_count() == 1 &&
                          memcmp_eq(fused_prep.q, ref_prep.q) &&
                          memcmp_eq(fused_prep.k, ref_prep.k) &&
                          memcmp_eq(fused_prep.v, ref_prep.v) &&
                          memcmp_eq(fused_db.first, ref_db.first) &&
                          memcmp_eq(fused_db.second, ref_db.second),
                      "moss_deltanet_flat_slice_hit_and_0_ulp");
            }
        }
    }

    // 2. Row boundaries {0, 1, 2, 3, 4, 77, 512} across bf16 and f16
    for (mx::Dtype dt : {mx::bfloat16, mx::float16}) {
        const auto cw = mx::astype(
            mx::random::normal({conv_width, 1, 4}, mx::float32, 0.0f, 0.4f, mx::random::key(3201)), dt);
        const auto alog = mx::astype(
            mx::random::normal({value_heads}, mx::float32, -2.0f, 0.5f, mx::random::key(3202)), dt);
        const auto dtb = mx::astype(
            mx::random::normal({value_heads}, mx::float32, 0.0f, 1.0f, mx::random::key(3203)), dt);
        mx::eval(cw, alog, dtb);

        for (int rows : {0, 1, 2, 3, 4, 77, 512}) {
            const auto qkv = rows == 0
                ? mx::zeros({0, conv_width}, dt)
                : mx::astype(mx::random::normal({rows, conv_width}, mx::float32, 0.0f, 1.1f, mx::random::key(3300 + rows)), dt);
            const auto a = rows == 0
                ? mx::zeros({0, value_heads}, dt)
                : mx::astype(mx::random::normal({rows, value_heads}, mx::float32, 0.0f, 3.0f, mx::random::key(3400 + rows)), dt);
            const auto b = rows == 0
                ? mx::zeros({0, value_heads}, dt)
                : mx::astype(mx::random::normal({rows, value_heads}, mx::float32, 0.0f, 4.0f, mx::random::key(3500 + rows)), dt);
            mx::eval(qkv, a, b);

            vf::moss::DeltanetQkvPrep ref_prep{Array(0.0f), Array(0.0f), Array(0.0f)};
            std::pair<Array, Array> ref_db{Array(0.0f), Array(0.0f)};
            {
                ScopedEnv off("VESPERFORGE_MOSS_DELTANET_FUSED", "0");
                ref_prep = vf::moss::deltanet_conv1d_qkv_prep(qkv, cw);
                ref_db = vf::moss::deltanet_decay_beta(a, b, alog, dtb);
                mx::eval(ref_prep.q, ref_prep.k, ref_prep.v, ref_db.first, ref_db.second);
            }
            {
                ScopedEnv on("VESPERFORGE_MOSS_DELTANET_FUSED", "1");
                vf::moss::reset_deltanet_conv1d_qkv_prep_hit_count();
                vf::moss::reset_deltanet_decay_beta_hit_count();
                const auto fused_prep = vf::moss::deltanet_conv1d_qkv_prep(qkv, cw);
                const auto fused_db = vf::moss::deltanet_decay_beta(a, b, alog, dtb);
                mx::eval(fused_prep.q, fused_prep.k, fused_prep.v, fused_db.first, fused_db.second);
                const uint64_t expected_hits = rows > 0 ? 1u : 0u;
                check(vf::moss::deltanet_conv1d_qkv_prep_hit_count() == expected_hits &&
                          vf::moss::deltanet_decay_beta_hit_count() == expected_hits &&
                          memcmp_eq(fused_prep.q, ref_prep.q) &&
                          memcmp_eq(fused_prep.k, ref_prep.k) &&
                          memcmp_eq(fused_prep.v, ref_prep.v) &&
                          memcmp_eq(fused_db.first, ref_db.first) &&
                          memcmp_eq(fused_db.second, ref_db.second),
                      "moss_deltanet_row_boundary_0_ulp");
            }
        }
    }

    // 3. qNaN, +/-Inf, all-zero (1e-12f floor), subnormal, -0.0f isolation and 0-ULP
    {
        const int rows = 12;
        auto qkv_clean = mx::astype(
            mx::random::normal({rows, conv_width}, mx::float32, 0.0f, 1.0f, mx::random::key(3601)), mx::bfloat16);
        auto cw = mx::astype(
            mx::random::normal({conv_width, 1, 4}, mx::float32, 0.0f, 0.5f, mx::random::key(3602)), mx::bfloat16);
        auto a_clean = mx::astype(
            mx::random::normal({rows, value_heads}, mx::float32, 0.0f, 2.0f, mx::random::key(3603)), mx::bfloat16);
        auto b_clean = mx::astype(
            mx::random::normal({rows, value_heads}, mx::float32, 0.0f, 2.0f, mx::random::key(3604)), mx::bfloat16);
        auto alog = mx::astype(
            mx::random::normal({value_heads}, mx::float32, -2.0f, 0.5f, mx::random::key(3605)), mx::bfloat16);
        auto dtb = mx::astype(
            mx::random::normal({value_heads}, mx::float32, 0.0f, 1.0f, mx::random::key(3606)), mx::bfloat16);
        mx::eval(qkv_clean, cw, a_clean, b_clean, alog, dtb);
        mx::synchronize();

        // Build poisoned qkv: row 2 has qNaN/+Inf/-Inf; rows 0..1 and 6..7 are completely unaffected
        // by row 2's 4-tap causal window [2..5]; rows 8..11 test all-zero, -0.0f, and subnormal.
        auto qkv_u16 = mx::contiguous(mx::view(qkv_clean, mx::uint16));
        mx::eval(qkv_u16);
        mx::synchronize();
        std::vector<uint16_t> qv(qkv_u16.data<uint16_t>(), qkv_u16.data<uint16_t>() + qkv_u16.size());
        qv[2u * conv_width + 3u] = 0x7fc1u;               // qNaN in Q
        qv[2u * conv_width + 2048u + 7u] = 0x7f80u;       // +Inf in K
        qv[2u * conv_width + 4096u + 11u] = 0xff80u;      // -Inf in V
        for (int r = 8; r <= 11; ++r) {
            std::fill(qv.begin() + static_cast<size_t>(r) * conv_width,
                      qv.begin() + static_cast<size_t>(r + 1) * conv_width,
                      static_cast<uint16_t>(0x0000u));
        }
        // Row 11: -0.0f and subnormal 0x0001u
        qv[11u * conv_width + 0u] = 0x8000u;
        qv[11u * conv_width + 1u] = 0x0001u;
        qv[11u * conv_width + 2048u] = 0x8000u;
        qv[11u * conv_width + 2049u] = 0x0001u;
        const auto qkv_poison = mx::view(Array(qv.data(), {rows, conv_width}, mx::uint16), mx::bfloat16);

        // Poison a and b on row 2 only, plus subnormal/-0.0f on row 4
        auto a_u16 = mx::contiguous(mx::view(a_clean, mx::uint16));
        auto b_u16 = mx::contiguous(mx::view(b_clean, mx::uint16));
        mx::eval(a_u16, b_u16);
        mx::synchronize();
        std::vector<uint16_t> av(a_u16.data<uint16_t>(), a_u16.data<uint16_t>() + a_u16.size());
        std::vector<uint16_t> bv(b_u16.data<uint16_t>(), b_u16.data<uint16_t>() + b_u16.size());
        av[2u * value_heads + 0u] = 0x7fc1u;
        av[2u * value_heads + 1u] = 0x7f80u;
        av[2u * value_heads + 2u] = 0xff80u;
        av[4u * value_heads + 0u] = 0x8000u;
        av[4u * value_heads + 1u] = 0x0001u;
        bv[2u * value_heads + 0u] = 0x7fc1u;
        bv[2u * value_heads + 1u] = 0x7f80u;
        bv[2u * value_heads + 2u] = 0xff80u;
        bv[4u * value_heads + 0u] = 0x8000u;
        bv[4u * value_heads + 1u] = 0x0001u;
        const auto a_poison = mx::view(Array(av.data(), {rows, value_heads}, mx::uint16), mx::bfloat16);
        const auto b_poison = mx::view(Array(bv.data(), {rows, value_heads}, mx::uint16), mx::bfloat16);
        mx::eval(qkv_poison, a_poison, b_poison);

        vf::moss::DeltanetQkvPrep ref_prep{Array(0.0f), Array(0.0f), Array(0.0f)};
        std::pair<Array, Array> ref_db{Array(0.0f), Array(0.0f)};
        vf::moss::DeltanetQkvPrep clean_prep{Array(0.0f), Array(0.0f), Array(0.0f)};
        std::pair<Array, Array> clean_db{Array(0.0f), Array(0.0f)};
        {
            ScopedEnv off("VESPERFORGE_MOSS_DELTANET_FUSED", "0");
            ref_prep = vf::moss::deltanet_conv1d_qkv_prep(qkv_poison, cw);
            ref_db = vf::moss::deltanet_decay_beta(a_poison, b_poison, alog, dtb);
            clean_prep = vf::moss::deltanet_conv1d_qkv_prep(qkv_clean, cw);
            clean_db = vf::moss::deltanet_decay_beta(a_clean, b_clean, alog, dtb);
            mx::eval(ref_prep.q, ref_prep.k, ref_prep.v, ref_db.first, ref_db.second,
                     clean_prep.q, clean_prep.k, clean_prep.v, clean_db.first, clean_db.second);
        }
        {
            ScopedEnv on("VESPERFORGE_MOSS_DELTANET_FUSED", "1");
            vf::moss::reset_deltanet_conv1d_qkv_prep_hit_count();
            vf::moss::reset_deltanet_decay_beta_hit_count();
            const auto fused_prep = vf::moss::deltanet_conv1d_qkv_prep(qkv_poison, cw);
            const auto fused_db = vf::moss::deltanet_decay_beta(a_poison, b_poison, alog, dtb);
            mx::eval(fused_prep.q, fused_prep.k, fused_prep.v, fused_db.first, fused_db.second);
            check(vf::moss::deltanet_conv1d_qkv_prep_hit_count() == 1 &&
                      vf::moss::deltanet_decay_beta_hit_count() == 1 &&
                      memcmp_eq(fused_prep.q, ref_prep.q) &&
                      memcmp_eq(fused_prep.k, ref_prep.k) &&
                      memcmp_eq(fused_prep.v, ref_prep.v) &&
                      memcmp_eq(fused_db.first, ref_db.first) &&
                      memcmp_eq(fused_db.second, ref_db.second),
                  "moss_deltanet_qnan_inf_zero_subnormal_0_ulp");

            // Check neighboring unaffected rows (rows 0..1 and 6..7 for conv1d; row 3 for decay_beta)
            const auto fq_head = mx::slice(fused_prep.q, {0, 0, 0, 0}, {1, 2, 16, 128});
            const auto cq_head = mx::slice(clean_prep.q, {0, 0, 0, 0}, {1, 2, 16, 128});
            const auto fq_mid = mx::slice(fused_prep.q, {0, 6, 0, 0}, {1, 8, 16, 128});
            const auto cq_mid = mx::slice(clean_prep.q, {0, 6, 0, 0}, {1, 8, 16, 128});
            const auto fk_mid = mx::slice(fused_prep.k, {0, 6, 0, 0}, {1, 8, 16, 128});
            const auto ck_mid = mx::slice(clean_prep.k, {0, 6, 0, 0}, {1, 8, 16, 128});
            const auto fv_mid = mx::slice(fused_prep.v, {0, 6, 0, 0}, {1, 8, 32, 128});
            const auto cv_mid = mx::slice(clean_prep.v, {0, 6, 0, 0}, {1, 8, 32, 128});
            const auto fd_row3 = mx::slice(fused_db.first, {0, 3, 0}, {1, 4, value_heads});
            const auto cd_row3 = mx::slice(clean_db.first, {0, 3, 0}, {1, 4, value_heads});
            const auto fb_row3 = mx::slice(fused_db.second, {0, 3, 0}, {1, 4, value_heads});
            const auto cb_row3 = mx::slice(clean_db.second, {0, 3, 0}, {1, 4, value_heads});
            check(memcmp_eq(fq_head, cq_head) &&
                      memcmp_eq(fq_mid, cq_mid) &&
                      memcmp_eq(fk_mid, ck_mid) &&
                      memcmp_eq(fv_mid, cv_mid) &&
                      memcmp_eq(fd_row3, cd_row3) &&
                      memcmp_eq(fb_row3, cb_row3),
                  "moss_deltanet_qnan_cross_row_isolation");
        }

        // CPU fallback check
        {
            ScopedEnv on("VESPERFORGE_MOSS_DELTANET_FUSED", "1");
            ScopedDevice cpu(mx::Device::cpu);
            vf::moss::reset_deltanet_conv1d_qkv_prep_hit_count();
            vf::moss::reset_deltanet_decay_beta_hit_count();
            const auto cpu_prep = vf::moss::deltanet_conv1d_qkv_prep(qkv_clean, cw);
            const auto cpu_db = vf::moss::deltanet_decay_beta(a_clean, b_clean, alog, dtb);
            mx::eval(cpu_prep.q, cpu_prep.k, cpu_prep.v, cpu_db.first, cpu_db.second);
            check(vf::moss::deltanet_conv1d_qkv_prep_hit_count() == 0 &&
                      vf::moss::deltanet_decay_beta_hit_count() == 0 &&
                      cpu_prep.q.shape() == mx::Shape{1, rows, 16, 128} &&
                      cpu_db.first.shape() == mx::Shape{1, rows, value_heads},
                  "moss_deltanet_cpu_fallback_zero_hits");
        }
    }

    // 4. Full encode() and encode_streaming() CFG pair 0-ULP vs VESPERFORGE_MOSS_DELTANET_FUSED=0
    {
        const std::string root = "model.language_model.";
        auto tensors = vf::test::make_moss_text_tensors();
        const auto dir = std::filesystem::temp_directory_path() /
            ("vf_moss_deltanet_e2e_" + std::to_string(static_cast<long>(getpid())));
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        const auto path = dir / "moss_synth_e2e.safetensors";
        mx::save_safetensors(path.string(), tensors, {});
        Weights w;
        for (auto& [k, v] : tensors) {
            if (k.starts_with(root)) {
                w.tensors.emplace(k, std::move(v));
            }
        }
        tensors.clear();

        const std::vector<uint32_t> pos_ids = {1, 5, 12, 3, 27, 9, 14};
        const std::vector<uint32_t> neg_ids = {2, 8, 19};

        Array ref_pos(0.0f), ref_neg(0.0f);
        {
            ScopedEnv off("VESPERFORGE_MOSS_DELTANET_FUSED", "0");
            vf::moss::reset_deltanet_conv1d_qkv_prep_hit_count();
            vf::moss::reset_deltanet_decay_beta_hit_count();
            ref_pos = vf::moss::encode(w, pos_ids);
            ref_neg = vf::moss::encode(w, neg_ids);
            mx::eval(ref_pos, ref_neg);
            check(vf::moss::deltanet_conv1d_qkv_prep_hit_count() == 0 &&
                      vf::moss::deltanet_decay_beta_hit_count() == 0,
                  "moss_deltanet_e2e_env_off_zero_hits");
        }
        {
            ScopedEnv on("VESPERFORGE_MOSS_DELTANET_FUSED", "1");
            vf::moss::reset_deltanet_conv1d_qkv_prep_hit_count();
            vf::moss::reset_deltanet_decay_beta_hit_count();
            const auto fused_pos = vf::moss::encode(w, pos_ids);
            const auto fused_neg = vf::moss::encode(w, neg_ids);
            mx::eval(fused_pos, fused_neg);
            check(vf::moss::deltanet_conv1d_qkv_prep_hit_count() == 48u &&
                      vf::moss::deltanet_decay_beta_hit_count() == 48u &&
                      memcmp_eq(fused_pos, ref_pos) &&
                      memcmp_eq(fused_neg, ref_neg),
                  "moss_deltanet_e2e_encode_cfg_0_ulp_and_48_hits");

            vf::moss::reset_deltanet_conv1d_qkv_prep_hit_count();
            vf::moss::reset_deltanet_decay_beta_hit_count();
            const auto streamed = vf::moss::encode_streaming(
                path.c_str(), pos_ids, std::span<const uint32_t>(neg_ids));
            check(vf::moss::deltanet_conv1d_qkv_prep_hit_count() == 48u &&
                      vf::moss::deltanet_decay_beta_hit_count() == 48u &&
                      streamed.negative.has_value() &&
                      memcmp_eq(streamed.positive, ref_pos) &&
                      memcmp_eq(*streamed.negative, ref_neg),
                  "moss_deltanet_e2e_streaming_cfg_0_ulp_and_48_hits");
        }
        std::filesystem::remove_all(dir);
    }
}

void test_stepped_text_encoder() {
    auto dir = (std::filesystem::temp_directory_path() / "vf-moss-stepped-te-XXXXXX").string();
    if (!::mkdtemp(dir.data())) {
        throw std::runtime_error("Cannot create stepped text encoder fixture directory");
    }
    const auto path = std::filesystem::path(dir) / "text.safetensors";
    {
        auto tensors = vf::test::make_moss_text_tensors();
        mx::save_safetensors(path.string(), tensors);
    }

    const std::array<uint32_t, 6> pos_ids{5, 3, 4, 5, 12, 27};
    const std::array<uint32_t, 4> neg_ids{12, 5, 6, 2};
    const Prompt empty;

    auto verify_case = [&](Prompt pos, std::optional<Prompt> neg, const char* name) {
        const auto ref = vf::moss::encode_streaming(path.c_str(), pos, neg);
        vf::moss::MossTextEncoder encoder(path.c_str(), pos, neg);
        check(encoder.num_layers() == 32, (std::string(name) + "_num_layers").c_str());
        int ticks = 0;
        bool done = false;
        while (!done) {
            done = encoder.step(2);
            ++ticks;
            if (ticks > 64) {
                break;
            }
        }
        const auto out = encoder.take_result();
        const bool ok = done &&
            ticks == 16 &&
            encoder.next_layer() == encoder.num_layers() &&
            memcmp_eq(out.positive, ref.positive) &&
            out.negative.has_value() == ref.negative.has_value() &&
            (!ref.negative || memcmp_eq(*out.negative, *ref.negative));
        check(ok, name);
    };

    verify_case(pos_ids, Prompt(neg_ids), "moss_text_encoder_stepped_matches_streaming_bit_exact_cfg");
    verify_case(pos_ids, Prompt(pos_ids), "moss_text_encoder_stepped_matches_streaming_bit_exact_identical");
    verify_case(pos_ids, std::nullopt, "moss_text_encoder_stepped_matches_streaming_bit_exact_single");
    verify_case(pos_ids, empty, "moss_text_encoder_stepped_matches_streaming_bit_exact_empty_neg");

    // Mid-flight destroy after 2 ticks (4 layers) must leave the device clean for later runs.
    {
        vf::moss::MossTextEncoder mid(path.c_str(), pos_ids, Prompt(neg_ids));
        check(!mid.step(2) && mid.next_layer() == 2, "moss_text_encoder_mid_flight_tick1");
        check(!mid.step(2) && mid.next_layer() == 4, "moss_text_encoder_mid_flight_tick2");
    }
    const auto after_destroy = vf::moss::encode_streaming(path.c_str(), pos_ids, Prompt(neg_ids));
    const auto ref_after = vf::moss::encode_streaming(path.c_str(), pos_ids, Prompt(neg_ids));
    check(memcmp_eq(after_destroy.positive, ref_after.positive) &&
              after_destroy.negative.has_value() &&
              memcmp_eq(*after_destroy.negative, *ref_after.negative),
          "moss_text_encoder_mid_flight_destroy_is_clean");

    std::filesystem::remove_all(dir);
}

} // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    test_deltanet_rms_norm_silu_gate_0_ulp_and_guards();
    test_deltanet_conv1d_qkv_prep_and_decay_beta_mechanical();
    vf::moss::reset_deltanet_rms_norm_silu_gate_hit_count();
    test_should_stream_budget();
    test_embed_disk_streaming();
    test_embed_disk_peak_and_budget();
    test_embed_header_fields_and_escaped_layer_budget();
    test_stepped_text_encoder();
    check(vf::moss::deltanet_rms_norm_silu_gate_hit_count() > 0,
          "moss_deltanet_rms_norm_silu_production_path_hits");
    mx::synchronize();
    if (failures != 0) {
        std::fprintf(stderr, "FAILED %d checks\n", failures);
        return 1;
    }
    std::printf("ALL CHECKS PASSED\n");
    return 0;
}
