#include "moss_cache_limit.hpp"
#include "quant_repack.hpp"
#include "stream_sync.hpp"

#include <mlx/backend/metal/device.h>
#include <mlx/config.h>
#include <mlx/device.h>
#include <mlx/memory.h>
#include <mlx/stream.h>
#include <os/signpost.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>

extern "C" bool vf_device_is_ultra() noexcept {
    static const bool ultra = []() noexcept -> bool {
        try {
            const auto& info = mlx::core::device_info(mlx::core::Device::gpu);
            const auto arch_it = info.find("architecture");
            const auto* arch =
                arch_it == info.end() ? nullptr : std::get_if<std::string>(&arch_it->second);
            if (arch && !arch->empty() && arch->back() == 'd') {
                return true;
            }
            const auto name_it = info.find("device_name");
            const auto* name =
                name_it == info.end() ? nullptr : std::get_if<std::string>(&name_it->second);
            if (name && name->find("Ultra") != std::string::npos) {
                return true;
            }
            if (arch && !arch->empty()) {
                const char tail = arch->back();
                if (tail == 'g' || tail == 'p' || tail == 's') {
                    return false;
                }
            }
        } catch (...) {
        }
        return false;
    }();
    return ultra;
}

extern "C" int32_t vf_device_gpu_cores() noexcept {
    try {
        if (!mlx::core::is_available(mlx::core::Device::gpu)) {
            return 0;
        }
        const auto& info = mlx::core::device_info(mlx::core::Device::gpu);
        for (const char* key : {"core_count", "gpu_core_count"}) {
            const auto it = info.find(key);
            if (it == info.end()) {
                continue;
            }
            const int32_t parsed = std::visit(
                [](const auto& value) -> int32_t {
                    using T = std::decay_t<decltype(value)>;
                    if constexpr (std::is_same_v<T, size_t>) {
                        const size_t capped =
                            std::min(value, static_cast<size_t>(std::numeric_limits<int32_t>::max()));
                        return static_cast<int32_t>(capped);
                    } else if constexpr (std::is_same_v<T, std::string>) {
                        int32_t out = 0;
                        const char* begin = value.data();
                        const char* end = begin + value.size();
                        const auto [ptr, ec] = std::from_chars(begin, end, out);
                        return (ec == std::errc() && ptr == end && out > 0) ? out : 0;
                    } else {
                        return 0;
                    }
                },
                it->second);
            if (parsed > 0) {
                return parsed;
            }
        }
        int32_t cores = 0;
        if (auto* pipe = popen("/usr/sbin/ioreg -r -c AGXAccelerator -d 1", "r")) {
            char line[4096];
            constexpr std::string_view key = "\"gpu-core-count\" = ";
            while (std::fgets(line, sizeof(line), pipe)) {
                const std::string_view sv(line);
                const auto pos = sv.find(key);
                if (pos != std::string_view::npos) {
                    const char* start = sv.data() + pos + key.size();
                    int32_t parsed = 0;
                    const auto [_, ec] = std::from_chars(start, sv.data() + sv.size(), parsed);
                    if (ec == std::errc() && parsed > 0) {
                        cores = parsed;
                    }
                    break;
                }
            }
            pclose(pipe);
        }
        return cores > 0 ? cores : 0;
    } catch (...) {
        return 0;
    }
}

extern "C" bool vf_mlx_is_nax_available() noexcept {
    try {
        return mlx::core::metal::is_nax_available();
    } catch (...) {
        return false;
    }
}

extern "C" bool vf_mlx_use_nax_tf32() noexcept {
    try {
        return mlx::core::metal::is_nax_available() &&
               mlx::core::config::get("MLX_ENABLE_TF32", 1) != 0;
    } catch (...) {
        return false;
    }
}

extern "C" void vf_mlx_memory(uint64_t* active, uint64_t* peak, uint64_t* cache) noexcept {
    try {
        *active = mlx::core::get_active_memory();
        *peak = mlx::core::get_peak_memory();
        *cache = mlx::core::get_cache_memory();
    } catch (...) {
        // Leave unavailable counters at zero.
    }
}

extern "C" bool vf_bench_set_cache_limit(uint64_t limit) noexcept {
    try {
        vf::moss::MossCacheLimit::exchange_base_limit(limit);
        return true;
    } catch (...) {
        return false;
    }
}

extern "C" bool vf_bench_exchange_cache_limit(uint64_t limit, uint64_t* previous) noexcept {
    if (!previous) {
        return false;
    }
    try {
        *previous = vf::moss::MossCacheLimit::exchange_base_limit(limit);
        return true;
    } catch (...) {
        return false;
    }
}

extern "C" bool vf_device_sync_all_streams() noexcept {
    try {
        vf::sync_current_thread_streams();
        return true;
    } catch (...) {
        return false;
    }
}

extern "C" void vf_device_clear_thread_streams() noexcept {
    try {
        mlx::core::clear_streams();
    } catch (...) {
    }
}

extern "C" bool vf_device_clear_cache() noexcept {
    try {
        mlx::core::clear_cache();
        return true;
    } catch (...) {
        return false;
    }
}

extern "C" void vf_mlx_synchronize_and_clear_cache() noexcept {
    try {
        vf::sync_current_thread_streams();
        mlx::core::clear_cache();
    } catch (...) {
    }
}

extern "C" bool vf_bench_switch_cache_limit(uint64_t limit) noexcept {
    try {
        if (!vf_device_sync_all_streams()) {
            return false;
        }
        mlx::core::clear_cache();
        return vf_bench_set_cache_limit(limit);
    } catch (...) {
        return false;
    }
}

extern "C" void vf_bench_flash_phase(bool decode, bool begin) noexcept {
    static const os_log_t log = os_log_create("org.vesperforge.signpost", OS_LOG_CATEGORY_POINTS_OF_INTEREST);
    static thread_local os_signpost_id_t phase_id = OS_SIGNPOST_ID_INVALID;
    if (begin) {
        phase_id = os_signpost_id_generate(log);
    }
    if (decode) {
        if (begin) {
            os_signpost_interval_begin(log, phase_id, "Decode");
        } else {
            os_signpost_interval_end(log, phase_id, "Decode");
        }
    } else if (begin) {
        os_signpost_interval_begin(log, phase_id, "Prefill");
    } else {
        os_signpost_interval_end(log, phase_id, "Prefill");
    }
}

static std::atomic<uint64_t> text_wired_limit{0};

extern "C" uint64_t vf_text_wired_limit() noexcept {
    return text_wired_limit.load(std::memory_order_relaxed);
}

extern "C" bool vf_text_wired_exchange(uint64_t requested, uint64_t* previous) noexcept {
    if (!previous) {
        return false;
    }
    try {
        mlx::core::synchronize(mlx::core::default_stream(mlx::core::Device::gpu));
        *previous = mlx::core::set_wired_limit(requested);
        text_wired_limit.store(requested, std::memory_order_relaxed);
        return true;
    } catch (...) {
        return false;
    }
}

extern "C" bool vf_glm_wired_exchange(uint64_t requested, uint64_t* previous) noexcept {
    return vf_text_wired_exchange(requested, previous);
}

namespace {

namespace qr = vf::quant_repack;

template<class Operation>
int quant_call(char* error, size_t capacity, Operation&& operation) noexcept {
    try {
        operation();
        return 0;
    } catch (const std::exception& failure) {
        std::snprintf(error, capacity, "%s", failure.what());
    } catch (...) {
        std::snprintf(error, capacity, "unknown conversion error");
    }
    return 1;
}

qr::Batch& batch(void* handle) {
    return static_cast<qr::Batch&>(*static_cast<vf::TensorBatch*>(handle));
}

// SafeTensors dtype codes shared with src/quant_convert.rs.
vf::mx::Dtype stored_dtype(int code) {
    switch (code) {
    case 0: return vf::mx::uint8;
    case 1: return vf::mx::int8;
    case 2: return vf::mx::int32;
    case 3: return vf::mx::uint32;
    case 4: return vf::mx::float16;
    case 5: return vf::mx::bfloat16;
    case 6: return vf::mx::float32;
    case 7: return vf::mx::int64;
    }
    throw std::runtime_error("unsupported SafeTensors dtype code " + std::to_string(code));
}

} // namespace

extern "C" void* vf_quant_batch_new() noexcept {
    try {
        return static_cast<vf::TensorBatch*>(new qr::Batch());
    } catch (...) {
        return nullptr;
    }
}

extern "C" void vf_quant_batch_free(void* handle) noexcept {
    delete &batch(handle);
}

// Allocate a staged tensor and return its bytes for the reader to fill.
extern "C" int vf_quant_stage(void* handle, const char* name, int dtype, const int64_t* shape,
                              size_t ndim, uint8_t** data, char* error, size_t capacity) noexcept {
    return quant_call(error, capacity, [&] {
        vf::mx::Shape dims;
        for (size_t i = 0; i < ndim; ++i) {
            if (shape[i] < 0 || shape[i] > INT32_MAX) {
                throw std::runtime_error(std::string("invalid tensor shape for ") + name);
            }
            dims.push_back(static_cast<int>(shape[i]));
        }
        auto array = qr::host_array(dims, stored_dtype(dtype));
        *data = array.data<uint8_t>();
        batch(handle).staged.insert_or_assign(name, std::move(array));
    });
}

// Move a staged tensor to the output under its MLX name.
extern "C" int vf_quant_keep(void* handle, const char* staged, const char* output, char* error,
                             size_t capacity) noexcept {
    return quant_call(error, capacity, [&] {
        auto& b = batch(handle);
        b.put(output, vf::ingest_tensor(b.source(staged)));
        b.staged.erase(staged);
    });
}

// `<prefix>.qweight`, `.qzeros` and `.scales` in AutoAWQ GEMM layout, or GEMV layout when
// `gemv` is set. GEMV words already hold 8 consecutive inputs of one output row.
extern "C" int vf_quant_awq(void* handle, const char* prefix, const char* output, int bits,
                            int group_size, bool gemv, char* error, size_t capacity) noexcept {
    return quant_call(error, capacity, [&] {
        auto& b = batch(handle);
        const std::string p = prefix;
        const std::string out = output;
        const auto& qweight = b.source(p + ".qweight");
        const auto& scales = b.source(p + ".scales");
        const auto& qzeros = b.source(p + ".qzeros");
        std::pair<vf::Array, vf::Array> offsets{vf::Array(0.0f), vf::Array(0.0f)};
        if (gemv) {
            const int n = qweight.ndim() == 2 ? qweight.shape(0) : 0;
            const int k = n ? qweight.shape(1) * 8 : 0;
            const int groups = group_size > 0 ? k / group_size : 0;
            if (bits != 4 || n == 0 || groups == 0 || k % group_size != 0 || scales.ndim() != 2 ||
                qzeros.ndim() != 2 || scales.shape(0) != n || qzeros.shape(0) != n ||
                scales.shape(1) < groups || qzeros.shape(1) * 8 < groups) {
                throw std::runtime_error("invalid AWQ GEMV tensors for " + p);
            }
            b.put(out + ".weight", vf::mx::view(qweight, vf::mx::uint32));
            offsets = qr::awq_gemv_offsets(scales, qzeros, groups);
        } else {
            if (bits != 4 || qweight.ndim() != 2 || scales.ndim() != 2 ||
                qweight.shape(1) * 8 != scales.shape(1) ||
                qweight.shape(0) != scales.shape(0) * group_size) {
                throw std::runtime_error("invalid AWQ tensors for " + p);
            }
            b.put(out + ".weight", qr::awq_weight(qweight, qweight.shape(0), scales.shape(1)));
            offsets = qr::affine_offsets(scales, qzeros, 4, true, 0);
        }
        auto& [s, z] = offsets;
        b.put(out + ".scales", std::move(s));
        b.put(out + ".biases", std::move(z));
        for (const auto* part : {".qweight", ".qzeros", ".scales"}) {
            b.staged.erase(p + part);
        }
    });
}

// `<prefix>.qweight`, `.qzeros`, `.scales` and optional `.g_idx` in GPTQ layout. Contiguous
// groups repack bit for bit. Activation-order groups become dense BF16, packed again with
// `dense_group`/`dense_bits` when `dense_bits` is nonzero.
extern "C" int vf_quant_gptq(void* handle, const char* prefix, const char* output, int bits,
                             bool v2, int dense_group, int dense_bits, bool* contiguous,
                             char* error, size_t capacity) noexcept {
    return quant_call(error, capacity, [&] {
        auto& b = batch(handle);
        const std::string p = prefix;
        const std::string out = output;
        const auto& qweight = b.source(p + ".qweight");
        const auto& scales = b.source(p + ".scales");
        const auto& qzeros = b.source(p + ".qzeros");
        if ((bits != 2 && bits != 4 && bits != 8) || qweight.ndim() != 2 || scales.ndim() != 2 ||
            qweight.shape(1) != scales.shape(1)) {
            throw std::runtime_error("invalid GPTQ tensors for " + p);
        }
        const int k = qweight.shape(0) * 32 / bits;
        const int groups = scales.shape(0);
        if (k % groups != 0) {
            throw std::runtime_error("invalid GPTQ group count for " + p);
        }
        const int group_size = k / groups;
        const int offset = v2 ? 0 : 1;
        *contiguous = true;
        auto g_idx = b.staged.find(p + ".g_idx");
        if (g_idx != b.staged.end()) {
            const auto& ids = g_idx->second;
            if (ids.size() != static_cast<size_t>(k)) {
                throw std::runtime_error("invalid GPTQ g_idx for " + p);
            }
            const auto* id = ids.data<int32_t>();
            for (int i = 0; i < k && *contiguous; ++i) {
                *contiguous = id[i] == i / group_size;
            }
        }
        if (*contiguous) {
            b.put(out + ".weight", qr::gptq_weight(qweight));
            auto [s, z] = qr::affine_offsets(scales, qzeros, bits, false, offset);
            b.put(out + ".scales", std::move(s));
            b.put(out + ".biases", std::move(z));
        } else {
            auto dense = qr::gptq_dense(qweight, scales, qzeros, g_idx->second, bits, offset);
            b.put_dense(out, std::move(dense), dense_group, dense_bits);
        }
        for (const auto* part : {".qweight", ".qzeros", ".scales", ".g_idx"}) {
            b.staged.erase(p + part);
        }
    });
}

// `<prefix>.weight` (E4M3 codes) and `<prefix>.weight_scale` staged by the reader.
extern "C" int vf_quant_fp8(void* handle, const char* prefix, const char* output, int block_n,
                            int block_k, int group_size, int bits, char* error,
                            size_t capacity) noexcept {
    return quant_call(error, capacity, [&] {
        auto& b = batch(handle);
        const std::string p = prefix;
        const auto& weight = b.source(p + ".weight");
        const auto& scale = b.source(p + ".weight_scale");
        if (weight.dtype() != vf::mx::uint8 || (weight.ndim() != 2 && weight.ndim() != 3)) {
            throw std::runtime_error("invalid FP8 weight for " + p);
        }
        const auto [n, k] = qr::fp8_block(weight, scale, block_n, block_k);
        b.put_dense(output, qr::fp8_dense(weight, scale, n, k), group_size, bits);
        b.staged.erase(p + ".weight");
        b.staged.erase(p + ".weight_scale");
    });
}

// `<prefix>.weight` U8 FP4 codes and `<prefix>.scales` U8 group scales. A nonzero
// `global_scale` is the MLX NVFP4 tensor amplitude.
extern "C" int vf_quant_fp4(void* handle, const char* prefix, const char* output,
                            float global_scale, char* error, size_t capacity) noexcept {
    return quant_call(error, capacity, [&] {
        auto& b = batch(handle);
        const std::string p = prefix;
        const std::string out = output;
        b.put(out + ".weight", qr::fp4_words(b.source(p + ".weight")));
        b.put(out + ".scales", vf::mx::view(b.source(p + ".scales"), vf::mx::uint8));
        if (global_scale != 0.0f) {
            b.put(out + ".global_scale", vf::mx::array(global_scale));
        }
        b.staged.erase(p + ".weight");
        b.staged.erase(p + ".scales");
    });
}

// Write the converted tensors as one MLX SafeTensors file.
extern "C" int vf_quant_save(void* handle, const char* path, char* error, size_t capacity) noexcept {
    return quant_call(error, capacity, [&] {
        vf::mx::save_safetensors(path, batch(handle).tensors);
    });
}

extern "C" uint64_t vf_quant_output_bytes(void* handle) noexcept {
    uint64_t bytes = 0;
    for (const auto& [_, tensor] : batch(handle).tensors) {
        bytes += tensor.nbytes();
    }
    return bytes;
}

// Drop converted and staged tensors and return freed buffers to the system.
extern "C" void vf_quant_clear(void* handle) noexcept {
    try {
        auto& b = batch(handle);
        b.tensors.clear();
        b.staged.clear();
        vf::mx::clear_cache();
    } catch (...) {
        // Clearing only releases memory.
    }
}
