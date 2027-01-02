#include "image_projection.hpp"
#include "stream_sync.hpp"
#include "moss.hpp"
#include "moss_dit.hpp"
#include "pinned_fd_reader.hpp"

#include <CoreFoundation/CoreFoundation.h>
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>

namespace vf::moss {
namespace {

template<class T>
using CFObject = std::unique_ptr<std::remove_pointer_t<T>, decltype(&CFRelease)>;

struct Output {
    const char* output;
    const char* noise;
    const char* dump;
    uint64_t seed;
};

enum class DenoiseRoute : int32_t {
    environment = 0,
    sequential = 1,
    paired = 2,
    paired_precast = 3,
    staged_environment = 4,
};

enum class Precision : int32_t { exact, auto_, fast };

struct Receipt {
    double seconds;
    double first_step_seconds;
    double steady_p50_seconds;
    double steady_p90_seconds;
    double steady_p95_seconds;
    double steady_p99_seconds;
    size_t full_steps;
    size_t cached_steps;
    size_t probe_fallbacks;
    size_t bf16_steps;
    size_t nonfinite_fallbacks;
    Precision precision_used;
};

struct Request {
    const char* text_encoder;
    const char* transformer;
    const char* vae;
    const Output* outputs;
    size_t output_count;
    Receipt* receipts;
    const uint32_t* positive_ids;
    size_t positive_length;
    const uint32_t* negative_ids;
    size_t negative_length;
    const float* sigmas;
    size_t sigma_count;
    int32_t width;
    int32_t height;
    float guidance;
    DenoiseRoute route;
    Precision precision;
    Sampler sampler;
};

struct EncodedConditioning {
    Array positive;
    std::optional<Array> negative;

    EncodedConditioning() : positive(0.0f) {}
};

struct NativeMossModelHandle {
    MossModel model;
    bool paired;
    bool timing;
};

struct NativeMossRunHandle {
    MossRun run;
    Array noise;
    Array positive_encoded;
    std::optional<Array> negative_encoded;
    std::chrono::steady_clock::time_point started;
    Precision requested_precision;
};

Weights load(const char* path) {
    if (!path || path[0] == '\0') {
        throw std::invalid_argument("MOSS weights path is empty");
    }
    auto [tensors, metadata] =
        vf::load_safetensors_nocache(std::filesystem::path(path), "MOSS weights");
    (void)metadata;
    Weights weights;
    for (auto& [name, tensor] : tensors) {
        weights.tensors.emplace(name, std::move(tensor));
    }
    return weights;
}

constexpr uint64_t gib = 1024ULL * 1024 * 1024;
// Most memory that images waiting for their decode may hold. 16 images of 2048x2048 fit.
constexpr size_t paused_image_budget = gib;

std::vector<uint8_t> extract_rgb_u8(const Array& image, int& h, int& w) {
    h = image.shape(1);
    w = image.shape(2);
    const auto rgb = mx::contiguous(mx::astype(255.0f * image, mx::uint8));
    mx::eval(rgb);
    const auto* data = rgb.data<uint8_t>();
    const size_t nbytes = static_cast<size_t>(w) * h * 3;
    return std::vector<uint8_t>(data, data + nbytes);
}

std::vector<float> extract_rgb_f32(const Array& image, int& h, int& w) {
    h = image.shape(1);
    w = image.shape(2);
    const auto rgb = mx::contiguous(mx::astype(image, mx::float32));
    mx::eval(rgb);
    const auto* data = rgb.data<float>();
    const size_t count = static_cast<size_t>(w) * h * 3;
    return std::vector<float>(data, data + count);
}

void write_png_rgb(const std::string& path, const std::vector<uint8_t>& rgb, int h, int w) {
    std::vector<uint8_t> rgba(static_cast<size_t>(w) * h * 4, 255);
    const size_t pixels = static_cast<size_t>(w) * h;
    for (size_t i = 0; i < pixels; ++i) {
        std::memcpy(rgba.data() + 4 * i, rgb.data() + 3 * i, 3);
    }
    CFObject<CFDataRef> bytes(CFDataCreate(nullptr, rgba.data(), rgba.size()), CFRelease);
    if (!bytes) {
        throw std::runtime_error("allocate PNG image bytes");
    }
    CFObject<CGDataProviderRef> provider(CGDataProviderCreateWithCFData(bytes.get()), CFRelease);
    CFObject<CGColorSpaceRef> colors(CGColorSpaceCreateWithName(kCGColorSpaceSRGB), CFRelease);
    if (!provider || !colors) {
        throw std::runtime_error("prepare PNG image data");
    }
    CFObject<CGImageRef> cg(
        CGImageCreate(w, h, 8, 32, static_cast<size_t>(w) * 4, colors.get(),
                      static_cast<CGBitmapInfo>(kCGImageAlphaNoneSkipLast), provider.get(), nullptr,
                      false, kCGRenderingIntentDefault), CFRelease);
    CFObject<CFURLRef> url(CFURLCreateFromFileSystemRepresentation(
        nullptr, reinterpret_cast<const UInt8*>(path.c_str()), path.size(), false), CFRelease);
    if (!cg || !url) {
        throw std::runtime_error("create PNG image or output path");
    }
    CFObject<CGImageDestinationRef> dest(
        CGImageDestinationCreateWithURL(url.get(), CFSTR("public.png"), 1, nullptr), CFRelease);
    if (!dest) {
        throw std::runtime_error("open PNG output");
    }
    CGImageDestinationAddImage(dest.get(), cg.get(), nullptr);
    if (!CGImageDestinationFinalize(dest.get())) {
        throw std::runtime_error("write PNG output");
    }
}

class AsyncPngWriter {
public:
    ~AsyncPngWriter() {
        if (worker_.joinable()) {
            worker_.join();
        }
    }

    void submit(std::string path, std::vector<uint8_t> rgb, int h, int w) {
        finish();
        worker_ = std::thread([this, path = std::move(path), rgb = std::move(rgb), h, w]() {
            try {
                write_png_rgb(path, rgb, h, w);
            } catch (...) {
                error_ = std::current_exception();
            }
        });
    }

    void finish() {
        if (worker_.joinable()) {
            worker_.join();
        }
        if (error_) {
            auto ex = error_;
            error_ = nullptr;
            std::rethrow_exception(ex);
        }
    }

private:
    std::thread worker_;
    std::exception_ptr error_;
};

Array initial_noise(const char* noise_path, uint64_t seed, int latent_channels, int h, int w) {
    const mx::Shape expected{1, latent_channels, h, w};
    if (!noise_path) {
        return mx::random::normal(expected, mx::float32, mx::random::key(seed));
    }
    auto [tensors, metadata] = mx::load_safetensors(noise_path);
    (void)metadata;
    auto it = tensors.find("noise");
    if (it == tensors.end() || it->second.shape() != expected || it->second.dtype() != mx::float32) {
        throw std::runtime_error("noise must be a float32 tensor of shape [1, C, height/16, width/16]");
    }
    return it->second;
}

bool enabled(const char* name, bool default_value = false) {
    const char* value = std::getenv(name);
    return value ? std::string_view(value) == "1" : default_value;
}

void write_error(char* error, size_t capacity, const char* msg) {
    if (error && capacity) {
        std::snprintf(error, capacity, "%s", msg ? msg : "Unknown MOSS inference error");
    }
}

void validate_sigma_schedule(const float* sigmas, size_t sigma_count) {
    if (!sigmas || sigma_count < 2 || sigmas[0] != 1.0f || sigmas[sigma_count - 1] != 0.0f) {
        throw std::invalid_argument(
            "Invalid MOSS sigma schedule (expected finite decreasing values from 1.0 to 0.0)");
    }
    for (size_t i = 0; i + 1 < sigma_count; ++i) {
        if (!std::isfinite(sigmas[i]) || !std::isfinite(sigmas[i + 1]) || sigmas[i] <= sigmas[i + 1]) {
            throw std::invalid_argument(
                "Invalid MOSS sigma schedule (expected finite decreasing values from 1.0 to 0.0)");
        }
    }
}

struct ResolvedRouteConfig {
    DenoiseOptions options;
    bool paired = false;
    bool precast_f32 = false;
    bool timing = false;
};

ResolvedRouteConfig resolve_route_config(DenoiseRoute route, Precision precision) {
    ResolvedRouteConfig res;
    res.timing = enabled("VESPERFORGE_MOSS_TIMING");
    const bool env_sequential = enabled("VESPERFORGE_MOSS_SEQUENTIAL", false);
    res.options = DenoiseOptions{
        enabled("VESPERFORGE_MOSS_COMPILED_SITU", true),
        enabled("VESPERFORGE_MOSS_COMPILED_RESIDUAL", true),
        enabled("VESPERFORGE_MOSS_ASYNC_BLOCKS", true),
        host_memory_bytes() <= 64 * gib,
    };
    const bool enough_mem_for_precast = host_memory_bytes() >= 64 * gib;
    if (route == DenoiseRoute::environment || route == DenoiseRoute::staged_environment) {
        if (env_sequential) {
            res.paired = false;
            res.precast_f32 = false;
        } else {
            res.paired = enabled("VESPERFORGE_MOSS_PAIRED_CFG", true);
            res.precast_f32 = enabled("VESPERFORGE_MOSS_PRECAST_FP32", enough_mem_for_precast && res.paired);
            if (res.precast_f32) {
                res.paired = true;
            }
        }
    } else {
        res.paired = route != DenoiseRoute::sequential;
        res.precast_f32 = route == DenoiseRoute::paired_precast;
    }
    // Staged admission reserves checkpoint-sized blocks.
    if (route == DenoiseRoute::staged_environment) {
        res.precast_f32 = false;
    }
    // Force the stock FP32 block path for A/B with VESPERFORGE_MOSS_BF16_FUSED=0.
    const auto* bf16_fused = std::getenv("VESPERFORGE_MOSS_BF16_FUSED");
    res.options.bf16_fused = precision != Precision::exact
        && (!bf16_fused || std::string_view(bf16_fused) != "0");
    return res;
}

Receipt build_receipt(const MossRun& run, Precision requested_precision, double total_seconds) {
    Receipt receipt{};
    receipt.seconds = total_seconds;
    receipt.first_step_seconds = run.first_step_seconds();
    receipt.steady_p50_seconds = run.steady_percentile(0.50);
    receipt.steady_p90_seconds = run.steady_percentile(0.90);
    receipt.steady_p95_seconds = run.steady_percentile(0.95);
    receipt.steady_p99_seconds = run.steady_percentile(0.99);
    receipt.full_steps = run.full_steps();
    receipt.bf16_steps = run.bf16_steps();
    receipt.nonfinite_fallbacks = run.nonfinite_fallbacks();
    const bool used_fast = requested_precision == Precision::fast && receipt.bf16_steps > 0;
    const bool used_auto = receipt.bf16_steps > 0;
    receipt.precision_used = used_fast ? Precision::fast
        : used_auto ? Precision::auto_ : Precision::exact;
    return receipt;
}

// True when an image may read its noise from a file that an earlier image of the same request writes.
bool noise_follows_dump(const Request& r) {
    const auto* end = r.outputs + r.output_count;
    const auto* dump = std::find_if(r.outputs, end, [](const Output& output) { return output.dump != nullptr; });
    return dump != end && std::any_of(dump + 1, end, [](const Output& output) { return output.noise != nullptr; });
}

void generate(const Request& r, size_t paused_budget = paused_image_budget) {
    validate_sigma_schedule(r.sigmas, r.sigma_count);
    const int h = r.height / 16, width = r.width / 16;
    vf::set_default_device(mx::Device::gpu);
    using Clock = std::chrono::steady_clock;
    const auto steps = r.sigma_count - 1;
    const auto sampler = sampler_from_raw(static_cast<int32_t>(r.sampler));
    auto cfg = resolve_route_config(r.route, r.precision);
    const auto report_seconds = [timing = cfg.timing](const char* stage, Clock::time_point start) {
        if (timing) {
            const std::chrono::duration<double> elapsed = Clock::now() - start;
            std::fprintf(stderr, "moss_timing %s %.9f\n", stage, elapsed.count());
        }
    };
    const bool bounded = cfg.options.bound_high_resolution(h * width);
    if (cfg.timing) {
        std::fprintf(stderr, "moss_config compiled_situ=%d compiled_residual=%d\n",
                     cfg.options.compiled_situ, cfg.options.compiled_residual);
        std::fprintf(stderr, "moss_routes paired_cfg=%d precast_f32=%d async_blocks=%d\n",
                     cfg.paired && !bounded, cfg.precast_f32, cfg.options.async_blocks && !bounded);
    }

    const auto text_start = Clock::now();
    Array positive(0.0f), negative(0.0f);
    std::fprintf(stderr, "MOSS text encoder\n");
    {
        std::optional<std::span<const uint32_t>> neg_ids;
        if (r.guidance != 1.0f) {
            neg_ids.emplace(r.negative_ids, r.negative_length);
        }
        auto encoded = encode_text_file(r.text_encoder, {r.positive_ids, r.positive_length}, neg_ids);
        positive = std::move(encoded.positive);
        if (encoded.negative) {
            negative = std::move(*encoded.negative);
        }
    }
    mx::synchronize();
    mx::clear_cache();
    report_seconds("text_encoder", text_start);
    if (cfg.timing) {
        std::fprintf(stderr, "moss_model_load text_encoder\n");
    }

    struct PendingImage {
        std::unique_ptr<MossRun> run;
        Array noise;
        double seconds = 0.0;
    };
    std::optional<MossModel> model;
    AsyncPngWriter png_writer;
    const std::vector<float> sigmas(r.sigmas, r.sigmas + r.sigma_count);

    // A queue denoises every image first and keeps its latent. The first decode then releases the DiT weights, so
    // they share memory with the VAE only when a non-finite image replays. A request that may read an earlier dump,
    // or whose waiting images exceed the budget, renders one image at a time with the DiT resident.
    bool queued = r.output_count > 1 && !noise_follows_dump(r);
    const auto advance_run = [&](MossRun& run) {
        while (!run.advance(std::numeric_limits<size_t>::max()).done && !run.awaits_decode()) {
            if (run.awaits_exact_weights()) {
                model->restore_exact_weights(load(r.transformer));
            }
        }
    };
    const auto seconds_since = [](Clock::time_point start) {
        return std::chrono::duration<double>(Clock::now() - start).count();
    };
    const auto finish_image = [&](size_t index, PendingImage image) {
        const Output& output = r.outputs[index];
        MossRun& run = *image.run;
        const auto decode_start = Clock::now();
        if (queued) {
            advance_run(run);
            report_seconds("vae_decode", decode_start);
        }
        if (cfg.timing) {
            const auto& stats = run.stats();
            std::fprintf(stderr, "moss_situ_counts fp32_inputs=%zu bf16_inputs=%zu compiled_gpu_outputs=%zu\n",
                         stats.fp32_inputs, stats.bf16_inputs, stats.compiled_gpu_outputs);
            std::fprintf(stderr, "moss_route_counts shared_steps=%zu shared_blocks=%zu isolated_attentions=%zu "
                         "block_syncs=%zu async_evals=%zu flow_syncs=%zu\n",
                         stats.shared_steps, stats.shared_blocks, stats.isolated_attentions,
                         stats.block_syncs, stats.async_evals, stats.flow_syncs);
            std::fprintf(stderr, "moss_mixed_projection_counts bf16_projections=%zu nonfinite_fallbacks=%zu\n",
                         stats.bf16_projections,
                         run.nonfinite_fallbacks());
        }

        const auto png_start = Clock::now();
        int img_h = 0, img_w = 0;
        auto rgb = extract_rgb_u8(run.image(), img_h, img_w);
        if (r.output_count > 1 && index + 1 < r.output_count) {
            png_writer.submit(output.output, std::move(rgb), img_h, img_w);
        } else {
            png_writer.finish();
            write_png_rgb(output.output, rgb, img_h, img_w);
        }
        report_seconds("write_png", png_start);
        if (output.dump) {
            const auto dump_start = Clock::now();
            std::unordered_map<std::string, Array> dump;
            dump.emplace("noise", image.noise);
            dump.emplace("positive", positive);
            if (r.guidance != 1.0f) {
                dump.emplace("negative", negative);
            }
            if (run.flow_cond_0()) {
                dump.emplace("flow_cond_0", *run.flow_cond_0());
            }
            if (run.flow_uncond_0()) {
                dump.emplace("flow_uncond_0", *run.flow_uncond_0());
            }
            dump.emplace("latent", mx::transpose(run.latent(), {0, 3, 1, 2}));
            dump.emplace("image", run.image());
            mx::save_safetensors(output.dump, dump);
            report_seconds("write_dump", dump_start);
        }
        r.receipts[index] = build_receipt(
            run, r.precision, image.seconds + seconds_since(decode_start));
    };

    std::vector<PendingImage> pending;
    for (size_t index = 0; index < r.output_count; ++index) {
        const Output& output = r.outputs[index];
        const auto image_start = index == 0 ? text_start : Clock::now();
        const auto denoise_start = Clock::now();
        std::fprintf(stderr, "MOSS denoise %zu steps\n", steps);
        if (!model) {
            auto dit_weights = load(r.transformer);
            const auto dit_cfg = DitConfig::from_weights(dit_weights);
            bool supports_bf16 = supports_bf16_projections_for_config(dit_weights, dit_cfg);
            bool online_convrot = false;
            if (r.precision != Precision::exact
                && online_convrot_enabled_for_config(dit_weights, dit_cfg, cfg.options)) {
                const auto quant_start = Clock::now();
                quantize_dit_blocks_to_convrot_in_place(dit_weights, dit_cfg);
                report_seconds("dit_convrot_quantize", quant_start);
                supports_bf16 = supports_bf16_projections_for_config(dit_weights, dit_cfg);
                online_convrot = true;
            }
            const bool supports_bf16_fused = supports_bf16_fused_for_config(dit_weights, dit_cfg);
            cfg.options.bf16_fused = cfg.options.bf16_fused && supports_bf16_fused;
            const bool precast_block_f32 = cfg.precast_f32 && !cfg.options.bf16_fused
                && supports_bf16;
            const int pos_len = positive.shape(0);
            const int neg_len = (r.guidance != 1.0f && negative.ndim() >= 1) ? negative.shape(0) : 0;
            const int seq_rows = moss_dit_seq_rows(
                h * width, pos_len, neg_len, cfg.paired && r.guidance != 1.0f && !bounded);
            const size_t act_bytes = moss_dit_activation_bytes(seq_rows, dit_cfg);
            std::shared_ptr<const MossDitLayerStream> dit_stream;
            if (!online_convrot && has_streamable_moss_blocks(dit_weights, dit_cfg)) {
                const int resident = resolve_moss_resident_layers(
                    dit_weights, dit_cfg, precast_block_f32, act_bytes);
                if (resident < dit_cfg.num_layers) {
                    auto split = split_moss_streamed_layers(
                        dit_weights, dit_cfg, resident, precast_block_f32);
                    if (split.active()) {
                        dit_stream = std::make_shared<MossDitLayerStream>(std::move(split));
                    }
                }
            }
            if (precast_block_f32) {
                const auto started = Clock::now();
                const int limit = dit_stream ? dit_stream->resident_layers : dit_cfg.num_layers;
                materialize_dit_weights_for_config(dit_weights, dit_cfg, cfg.timing, limit);
                report_seconds("dit_weight_materialization", started);
            }
            model.emplace(
                std::move(dit_weights),
                dit_cfg,
                std::move(dit_stream),
                std::nullopt,
                std::string(r.vae),
                cfg.options,
                cfg.precast_f32,
                supports_bf16,
                online_convrot,
                act_bytes);
            mx::clear_cache();
            if (cfg.timing) {
                std::fprintf(stderr, "moss_model_load dit\n");
            }
        }
        auto noise = initial_noise(output.noise, output.seed, model->config().latent_channels, h, width);
        auto run = std::make_unique<MossRun>(
            *model,
            positive,
            r.guidance != 1.0f ? &negative : nullptr,
            noise,
            sigmas,
            h,
            width,
            r.guidance,
            cfg.paired,
            output.dump != nullptr,
            r.output_count == 1,
            cfg.timing,
            sampler);
        report_seconds("denoise_setup", denoise_start);

        if (queued && index == 0) {
            size_t paused_bytes = 0;
            for (size_t i = 0; i < r.output_count; ++i) {
                paused_bytes += run->paused_bytes(r.outputs[i].dump != nullptr);
            }
            queued = paused_bytes <= paused_budget;
        }
        if (queued) {
            run->pause_before_decode();
        }
        advance_run(*run);
        report_seconds("denoise_total", denoise_start);
        PendingImage image{std::move(run), std::move(noise), seconds_since(image_start)};
        if (queued) {
            pending.push_back(std::move(image));
        } else {
            finish_image(index, std::move(image));
        }
    }

    for (size_t index = 0; index < pending.size(); ++index) {
        finish_image(index, std::move(pending[index]));
    }
    png_writer.finish();
}

} // namespace
} // namespace vf::moss

extern "C" int vf_moss_generate(const vf::moss::Request* request, char* error, size_t capacity) noexcept {
    try {
        vf::moss::generate(*request);
        return 0;
    } catch (const std::exception& exception) {
        vf::moss::write_error(error, capacity, exception.what());
    } catch (...) {
        vf::moss::write_error(error, capacity, "Unknown MOSS inference error");
    }
    return 1;
}

extern "C" bool vf_moss_w8a8_nax_available() noexcept {
    try {
        return vf::image_proj::w8a8_nax_available(vf::mx::Device::gpu);
    } catch (...) {
        return false;
    }
}

extern "C" int vf_moss_model_create_empty(
    const char* vae_path,
    int32_t route_raw,
    int32_t precision_raw,
    bool header_online_convrot,
    void** out_model,
    char* error,
    size_t capacity) noexcept {
    try {
        using namespace vf;
        using namespace vf::moss;
        vf::set_default_device(mx::Device::gpu);
        const auto route = static_cast<DenoiseRoute>(route_raw);
        const auto precision = static_cast<Precision>(precision_raw);
        auto cfg = resolve_route_config(route, precision);
        std::optional<vf::Weights> vae_weights;
        std::string vae_str = vae_path ? std::string(vae_path) : std::string{};
        auto handle = std::make_unique<NativeMossModelHandle>(NativeMossModelHandle{
            MossModel(std::move(vae_weights), std::move(vae_str), cfg.options, cfg.precast_f32),
            cfg.paired,
            cfg.timing,
        });
        if (header_online_convrot) {
            handle->model.enable_streaming_online_convrot();
        }
        *out_model = handle.release();
        return 0;
    } catch (const std::exception& e) {
        vf::moss::write_error(error, capacity, e.what());
    } catch (...) {
        vf::moss::write_error(error, capacity, "Unknown error creating empty MOSS model");
    }
    return 1;
}

extern "C" bool vf_moss_model_streaming_online_convrot(const void* model) noexcept {
    return model
        && static_cast<const vf::moss::NativeMossModelHandle*>(model)->model.streaming_online_convrot();
}

extern "C" int vf_moss_model_load_lazy_fd(
    void* model,
    int fd,
    const char* label,
    char* error,
    size_t capacity) noexcept {
    try {
        if (!model) {
            throw std::invalid_argument("null MOSS model handle");
        }
        auto* h = static_cast<vf::moss::NativeMossModelHandle*>(model);
        h->model.load_lazy_dit_fd(fd, label ? std::string(label) : std::string("MOSS DiT"));
        return 0;
    } catch (const std::exception& e) {
        vf::moss::write_error(error, capacity, e.what());
    } catch (...) {
        vf::moss::write_error(error, capacity, "Unknown error loading lazy MOSS DiT fd");
    }
    return 1;
}

extern "C" int vf_moss_model_restore_exact_lazy_fd(
    void* model,
    int fd,
    const char* label,
    char* error,
    size_t capacity) noexcept {
    try {
        if (!model) {
            throw std::invalid_argument("null MOSS model handle");
        }
        auto* h = static_cast<vf::moss::NativeMossModelHandle*>(model);
        h->model.restore_exact_lazy_fd(fd, label ? std::string(label) : std::string("MOSS DiT"));
        return 0;
    } catch (const std::exception& e) {
        vf::moss::write_error(error, capacity, e.what());
    } catch (...) {
        vf::moss::write_error(error, capacity, "Unknown error restoring lazy MOSS DiT fd");
    }
    return 1;
}

extern "C" size_t vf_moss_model_resident_dit_layers(const void* model) noexcept {
    if (!model) {
        return 0;
    }
    const int resident = static_cast<const vf::moss::NativeMossModelHandle*>(model)->model.resident_dit_layers();
    return resident > 0 ? static_cast<size_t>(resident) : 0;
}

extern "C" int vf_moss_model_insert_pristine_tensor(
    void* model,
    const char* name,
    const vf::moss::NativeTensorBytes* bytes,
    char* error,
    size_t capacity) noexcept {
    try {
        auto* h = static_cast<vf::moss::NativeMossModelHandle*>(model);
        h->model.insert_pristine_tensor(name, *bytes);
        return 0;
    } catch (const std::exception& e) {
        vf::moss::write_error(error, capacity, e.what());
    } catch (...) {
        vf::moss::write_error(error, capacity, "Unknown error inserting pristine tensor");
    }
    return 1;
}

extern "C" int vf_moss_model_finalize(
    void* model,
    bool* out_precast_f32,
    bool* out_supports_bf16,
    bool* out_paired,
    char* error,
    size_t capacity) noexcept {
    try {
        using namespace vf;
        using namespace vf::moss;
        auto* h = static_cast<NativeMossModelHandle*>(model);
        h->model.compute_config();
        h->model.finalize_dit_weights(h->timing);
        mx::clear_cache();
        if (out_precast_f32) *out_precast_f32 = h->model.resident_block_fp32();
        if (out_supports_bf16) *out_supports_bf16 = h->model.supports_bf16();
        if (out_paired) *out_paired = h->paired;
        return 0;
    } catch (const std::exception& e) {
        vf::moss::write_error(error, capacity, e.what());
    } catch (...) {
        vf::moss::write_error(error, capacity, "Unknown error finalizing MOSS model");
    }
    return 1;
}

extern "C" int vf_moss_model_finalize_step(
    void* model,
    size_t max_layers,
    bool* out_done,
    bool* out_precast_f32,
    bool* out_supports_bf16,
    bool* out_paired,
    char* error,
    size_t capacity) noexcept {
    try {
        using namespace vf;
        using namespace vf::moss;
        if (!model) {
            throw std::invalid_argument("null MOSS model handle");
        }
        auto* h = static_cast<NativeMossModelHandle*>(model);
        const bool done = h->model.finalize_dit_weights_step(max_layers, h->timing);
        if (done) {
            mx::clear_cache();
            if (out_precast_f32) *out_precast_f32 = h->model.resident_block_fp32();
            if (out_supports_bf16) *out_supports_bf16 = h->model.supports_bf16();
            if (out_paired) *out_paired = h->paired;
        }
        if (out_done) *out_done = done;
        return 0;
    } catch (const std::exception& e) {
        vf::moss::write_error(error, capacity, e.what());
    } catch (...) {
        vf::moss::write_error(error, capacity, "Unknown error stepping MOSS model finalize");
    }
    return 1;
}

extern "C" void vf_moss_model_destroy(void* model) noexcept {
    delete static_cast<vf::moss::NativeMossModelHandle*>(model);
}

extern "C" int vf_moss_model_begin_exact_restore_lazy_fd(
    void* model,
    int fd,
    const char* label,
    char* error,
    size_t capacity) noexcept {
    try {
        if (!model) {
            throw std::invalid_argument("null MOSS model handle");
        }
        static_cast<vf::moss::NativeMossModelHandle*>(model)->model.begin_exact_restore_lazy_fd(
            fd, label ? std::string(label) : std::string());
        return 0;
    } catch (const std::exception& e) {
        vf::moss::write_error(error, capacity, e.what());
    } catch (...) {
        vf::moss::write_error(error, capacity, "Unknown error staging MOSS lazy FD exact restore");
    }
    return 1;
}

extern "C" int vf_moss_model_commit_exact_restore(
    void* model,
    char* error,
    size_t capacity) noexcept {
    try {
        if (!model) {
            throw std::invalid_argument("null MOSS model handle");
        }
        static_cast<vf::moss::NativeMossModelHandle*>(model)->model.commit_exact_restore();
        return 0;
    } catch (const std::exception& e) {
        vf::moss::write_error(error, capacity, e.what());
    } catch (...) {
        vf::moss::write_error(error, capacity, "Unknown error committing MOSS exact restore");
    }
    return 1;
}

extern "C" void vf_moss_model_abort_exact_restore(void* model) noexcept {
    if (model) {
        static_cast<vf::moss::NativeMossModelHandle*>(model)->model.abort_exact_restore();
    }
}

extern "C" int vf_moss_model_finish_exact_restore(
    void* model,
    char* error,
    size_t capacity) noexcept {
    try {
        if (!model) {
            throw std::invalid_argument("null MOSS model handle");
        }
        static_cast<vf::moss::NativeMossModelHandle*>(model)->model.finish_exact_restore();
        return 0;
    } catch (const std::exception& e) {
        vf::moss::write_error(error, capacity, e.what());
    } catch (...) {
        vf::moss::write_error(error, capacity, "Unknown error finishing MOSS exact restore");
    }
    return 1;
}

extern "C" void vf_moss_model_gpu_fence(void* model) noexcept {
    if (model) {
        static_cast<vf::moss::NativeMossModelHandle*>(model)->model.gpu_fence();
    }
}

extern "C" int vf_moss_model_begin_lora_tx(
    void* model,
    char* error,
    size_t capacity) noexcept {
    try {
        if (!model) {
            throw std::invalid_argument("null MOSS model handle");
        }
        static_cast<vf::moss::NativeMossModelHandle*>(model)->model.begin_lora_transaction();
        return 0;
    } catch (const std::exception& e) {
        vf::moss::write_error(error, capacity, e.what());
    } catch (...) {
        vf::moss::write_error(error, capacity, "Unknown error beginning MOSS LoRA transaction");
    }
    return 1;
}

extern "C" int vf_moss_model_commit_lora_tx(
    void* model,
    char* error,
    size_t capacity) noexcept {
    try {
        if (!model) {
            throw std::invalid_argument("null MOSS model handle");
        }
        static_cast<vf::moss::NativeMossModelHandle*>(model)->model.commit_lora_transaction();
        return 0;
    } catch (const std::exception& e) {
        vf::moss::write_error(error, capacity, e.what());
    } catch (...) {
        vf::moss::write_error(error, capacity, "Unknown error committing MOSS LoRA transaction");
    }
    return 1;
}

extern "C" void vf_moss_model_abort_lora_tx(void* model) noexcept {
    if (model) {
        static_cast<vf::moss::NativeMossModelHandle*>(model)->model.abort_lora_transaction();
    }
}

extern "C" int vf_moss_model_restore_tensor(
    void* model,
    const char* name,
    const vf::moss::NativeTensorBytes* bytes,
    bool is_block,
    char* error,
    size_t capacity) noexcept {
    try {
        auto* h = static_cast<vf::moss::NativeMossModelHandle*>(model);
        h->model.restore_pristine_tensor(name, *bytes, is_block);
        return 0;
    } catch (const std::exception& e) {
        vf::moss::write_error(error, capacity, e.what());
    } catch (...) {
        vf::moss::write_error(error, capacity, "Unknown error restoring tensor");
    }
    return 1;
}

extern "C" int vf_moss_model_apply_lora_tensor(
    void* model,
    const char* name,
    const vf::moss::NativeTensorBytes* pristine_bytes,
    const vf::moss::NativeLoraTensorOp* ops,
    size_t op_count,
    bool is_block,
    char* error,
    size_t capacity) noexcept {
    try {
        auto* h = static_cast<vf::moss::NativeMossModelHandle*>(model);
        h->model.apply_lora_to_tensor(name, *pristine_bytes, ops, op_count, is_block);
        return 0;
    } catch (const std::exception& e) {
        vf::moss::write_error(error, capacity, e.what());
    } catch (...) {
        vf::moss::write_error(error, capacity, "Unknown error fusing LoRA tensor");
    }
    return 1;
}

extern "C" int vf_moss_model_weight_dtype(
    void* model,
    const char* name,
    int32_t* out_dtype,
    char* error,
    size_t capacity) noexcept {
    try {
        using namespace vf;
        using namespace vf::moss;
        if (!model || !name) {
            throw std::invalid_argument("null MOSS model handle or weight name");
        }
        auto* h = static_cast<NativeMossModelHandle*>(model);
        const auto dt = h->model.query_dit_weight_dtype(name);
        if (out_dtype) {
            if (dt == mx::float32) {
                *out_dtype = static_cast<int32_t>(NativeDType::f32);
            } else if (dt == mx::bfloat16) {
                *out_dtype = static_cast<int32_t>(NativeDType::bf16);
            } else if (dt == mx::float16) {
                *out_dtype = static_cast<int32_t>(NativeDType::f16);
            } else if (dt == mx::int8) {
                *out_dtype = static_cast<int32_t>(NativeDType::i8);
            } else if (dt == mx::uint8) {
                *out_dtype = static_cast<int32_t>(NativeDType::u8);
            } else {
                throw std::runtime_error("unexpected resident tensor dtype");
            }
        }
        return 0;
    } catch (const std::exception& e) {
        vf::moss::write_error(error, capacity, e.what());
    } catch (...) {
        vf::moss::write_error(error, capacity, "Unknown error querying weight dtype");
    }
    return 1;
}

extern "C" float* vf_moss_model_read_weight_f32(
    void* model,
    const char* name,
    int32_t* out_shape,
    size_t max_dims,
    size_t* out_ndim,
    size_t* out_len,
    char* error,
    size_t capacity) noexcept {
    try {
        if (!model || !name) {
            throw std::invalid_argument("null MOSS model handle or weight name");
        }
        auto* h = static_cast<vf::moss::NativeMossModelHandle*>(model);
        auto f32 = h->model.read_dit_weight_f32(name);
        const size_t ndim = static_cast<size_t>(f32.ndim());
        if (out_ndim) *out_ndim = ndim;
        if (out_shape) {
            for (size_t i = 0; i < std::min(ndim, max_dims); ++i) {
                out_shape[i] = f32.shape(static_cast<int>(i));
            }
        }
        const size_t n = f32.size();
        if (out_len) *out_len = n;
        auto* buf = new float[n];
        std::memcpy(buf, f32.data<float>(), n * sizeof(float));
        return buf;
    } catch (const std::exception& e) {
        vf::moss::write_error(error, capacity, e.what());
    } catch (...) {
        vf::moss::write_error(error, capacity, "Unknown error reading weight");
    }
    return nullptr;
}

extern "C" void vf_moss_free_f32_buf(float* ptr) noexcept {
    delete[] ptr;
}

extern "C" int vf_moss_encode_text(
    const char* text_encoder_path,
    const uint32_t* positive_ids,
    size_t positive_length,
    const uint32_t* negative_ids,
    size_t negative_length,
    float guidance,
    size_t resident_bytes,
    void** out_cond,
    char* error,
    size_t capacity) noexcept {
    try {
        using namespace vf;
        using namespace vf::moss;
        vf::set_default_device(mx::Device::gpu);
        Array pos(0.0f);
        std::optional<Array> neg;
        {
            std::optional<std::span<const uint32_t>> neg_ids;
            if (guidance != 1.0f) {
                neg_ids.emplace(negative_ids, negative_length);
            }
            auto encoded = encode_text_file(
                text_encoder_path, {positive_ids, positive_length}, neg_ids, resident_bytes);
            pos = std::move(encoded.positive);
            neg = std::move(encoded.negative);
        }
        auto* cond = new EncodedConditioning();
        cond->positive = std::move(pos);
        cond->negative = std::move(neg);
        *out_cond = cond;
        return 0;
    } catch (const std::exception& e) {
        vf::moss::write_error(error, capacity, e.what());
    } catch (...) {
        vf::moss::write_error(error, capacity, "Unknown error encoding MOSS prompt");
    }
    return 1;
}

extern "C" int vf_moss_text_encoder_create(
    const char* text_encoder_path,
    const uint32_t* positive_ids,
    size_t positive_length,
    const uint32_t* negative_ids,
    size_t negative_length,
    float guidance,
    void** out_encoder,
    char* error,
    size_t capacity) noexcept {
    try {
        using namespace vf;
        using namespace vf::moss;
        vf::set_default_device(mx::Device::gpu);
        std::optional<std::span<const uint32_t>> neg_ids;
        if (guidance != 1.0f) {
            neg_ids.emplace(negative_ids, negative_length);
        }
        auto* encoder = new MossTextEncoder(
            text_encoder_path, {positive_ids, positive_length}, neg_ids);
        *out_encoder = encoder;
        return 0;
    } catch (const std::exception& e) {
        vf::moss::write_error(error, capacity, e.what());
    } catch (...) {
        vf::moss::write_error(error, capacity, "Unknown error creating MOSS text encoder");
    }
    return 1;
}

extern "C" int vf_moss_text_encoder_step(
    void* encoder_ptr,
    int32_t max_layers,
    bool* out_done,
    char* error,
    size_t capacity) noexcept {
    try {
        if (!encoder_ptr || !out_done) {
            vf::moss::write_error(error, capacity, "Null MOSS text encoder handle");
            return 1;
        }
        vf::set_default_device(mlx::core::Device::gpu);
        auto* encoder = static_cast<vf::moss::MossTextEncoder*>(encoder_ptr);
        *out_done = encoder->step(static_cast<int>(max_layers));
        return 0;
    } catch (const std::exception& e) {
        vf::moss::write_error(error, capacity, e.what());
    } catch (...) {
        vf::moss::write_error(error, capacity, "Unknown error stepping MOSS text encoder");
    }
    return 1;
}

extern "C" int vf_moss_text_encoder_take_conditioning(
    void* encoder_ptr,
    void** out_cond,
    char* error,
    size_t capacity) noexcept {
    try {
        if (!encoder_ptr || !out_cond) {
            vf::moss::write_error(error, capacity, "Null MOSS text encoder handle");
            return 1;
        }
        vf::set_default_device(mlx::core::Device::gpu);
        auto* encoder = static_cast<vf::moss::MossTextEncoder*>(encoder_ptr);
        auto encoded = encoder->take_result();
        auto* cond = new vf::moss::EncodedConditioning();
        cond->positive = std::move(encoded.positive);
        cond->negative = std::move(encoded.negative);
        *out_cond = cond;
        return 0;
    } catch (const std::exception& e) {
        vf::moss::write_error(error, capacity, e.what());
    } catch (...) {
        vf::moss::write_error(error, capacity, "Unknown error taking MOSS conditioning");
    }
    return 1;
}

extern "C" void vf_moss_text_encoder_destroy(void* encoder_ptr) noexcept {
    delete static_cast<vf::moss::MossTextEncoder*>(encoder_ptr);
}

extern "C" void vf_moss_clear_cache() noexcept {
    try {
        mlx::core::synchronize();
        mlx::core::clear_cache();
    } catch (...) {
    }
}

extern "C" int vf_moss_cond_synthetic(
    const float* pos_f32,
    int32_t pos_rows,
    int32_t pos_cols,
    const float* neg_f32,
    int32_t neg_rows,
    int32_t neg_cols,
    void** out_cond,
    char* error,
    size_t capacity) noexcept {
    try {
        using namespace vf;
        using namespace vf::moss;
        vf::set_default_device(mx::Device::gpu);
        auto pos = Array(pos_f32, {pos_rows, pos_cols}, mx::float32);
        mx::eval(pos);
        std::optional<Array> neg;
        if (neg_f32 && neg_rows > 0 && neg_cols > 0) {
            neg.emplace(Array(neg_f32, {neg_rows, neg_cols}, mx::float32));
            mx::eval(*neg);
        }
        auto* cond = new EncodedConditioning();
        cond->positive = std::move(pos);
        cond->negative = std::move(neg);
        *out_cond = cond;
        return 0;
    } catch (const std::exception& e) {
        vf::moss::write_error(error, capacity, e.what());
    } catch (...) {
        vf::moss::write_error(error, capacity, "Unknown error creating synthetic conditioning");
    }
    return 1;
}

extern "C" int vf_moss_cond_synthetic_bf16(
    const float* pos_f32,
    int32_t pos_rows,
    int32_t pos_cols,
    const float* neg_f32,
    int32_t neg_rows,
    int32_t neg_cols,
    void** out_cond,
    char* error,
    size_t capacity) noexcept {
    try {
        using namespace vf;
        using namespace vf::moss;
        vf::set_default_device(mx::Device::gpu);
        auto pos = mx::astype(Array(pos_f32, {pos_rows, pos_cols}, mx::float32), mx::bfloat16);
        mx::eval(pos);
        std::optional<Array> neg;
        if (neg_f32 && neg_rows > 0 && neg_cols > 0) {
            neg.emplace(mx::astype(Array(neg_f32, {neg_rows, neg_cols}, mx::float32), mx::bfloat16));
            mx::eval(*neg);
        }
        auto* cond = new EncodedConditioning();
        cond->positive = std::move(pos);
        cond->negative = std::move(neg);
        *out_cond = cond;
        return 0;
    } catch (const std::exception& e) {
        vf::moss::write_error(error, capacity, e.what());
    } catch (...) {
        vf::moss::write_error(error, capacity, "Unknown error creating synthetic BF16 conditioning");
    }
    return 1;
}

extern "C" void vf_moss_cond_destroy(void* cond) noexcept {
    delete static_cast<vf::moss::EncodedConditioning*>(cond);
}

extern "C" int vf_moss_run_create(
    void* model,
    void* cond,
    const char* noise_path,
    uint64_t seed,
    const float* sigmas,
    size_t sigma_count,
    int32_t width,
    int32_t height,
    float guidance,
    int32_t requested_precision,
    bool record_dump,
    bool release_dit_on_finish,
    int32_t sampler_raw,
    void** out_run,
    char* error,
    size_t capacity) noexcept {
    try {
        using namespace vf;
        using namespace vf::moss;
        auto* mh = static_cast<NativeMossModelHandle*>(model);
        auto* ch = static_cast<EncodedConditioning*>(cond);
        validate_sigma_schedule(sigmas, sigma_count);
        const auto sampler = sampler_from_raw(sampler_raw);
        const auto precision = static_cast<Precision>(requested_precision);
        const bool exact = precision == Precision::exact;
        const int h = height / 16;
        const int w = width / 16;
        auto noise = initial_noise(noise_path, seed, mh->model.config().latent_channels, h, w);
        std::vector<float> sigma_vec(sigmas, sigmas + sigma_count);
        const Array* neg_ptr = (guidance != 1.0f && ch->negative) ? &*ch->negative : nullptr;
        auto* rh = new NativeMossRunHandle{
            MossRun(
                mh->model,
                ch->positive,
                neg_ptr,
                noise,
                std::move(sigma_vec),
                h,
                w,
                guidance,
                mh->paired,
                record_dump,
                release_dit_on_finish,
                mh->timing,
                sampler,
                exact),
            std::move(noise),
            ch->positive,
            ch->negative,
            std::chrono::steady_clock::now(),
            precision,
        };
        *out_run = rh;
        return 0;
    } catch (const std::exception& e) {
        vf::moss::write_error(error, capacity, e.what());
    } catch (...) {
        vf::moss::write_error(error, capacity, "Unknown error creating MOSS run");
    }
    return 1;
}

extern "C" void vf_moss_run_destroy(void* run) noexcept {
    delete static_cast<vf::moss::NativeMossRunHandle*>(run);
}

extern "C" int vf_moss_run_advance(
    void* run,
    size_t max_blocks,
    vf::moss::MossRunStepProgress* out_progress,
    char* error,
    size_t capacity) noexcept {
    try {
        auto* rh = static_cast<vf::moss::NativeMossRunHandle*>(run);
        const auto p = rh->run.advance(max_blocks);
        if (out_progress) {
            *out_progress = p;
        }
        return 0;
    } catch (const std::exception& e) {
        vf::moss::write_error(error, capacity, e.what());
    } catch (...) {
        vf::moss::write_error(error, capacity, "Unknown error advancing MOSS run");
    }
    return 1;
}

extern "C" bool vf_moss_run_awaits_exact_weights(const void* run) noexcept {
    return run && static_cast<const vf::moss::NativeMossRunHandle*>(run)->run.awaits_exact_weights();
}

extern "C" uint8_t* vf_moss_run_take_frame_u8(
    void* run,
    uint32_t* out_width,
    uint32_t* out_height,
    size_t* out_len,
    char* error,
    size_t capacity) noexcept {
    try {
        auto* rh = static_cast<vf::moss::NativeMossRunHandle*>(run);
        int h = 0, w = 0;
        auto rgb = vf::moss::extract_rgb_u8(rh->run.image(), h, w);
        if (out_width) *out_width = static_cast<uint32_t>(w);
        if (out_height) *out_height = static_cast<uint32_t>(h);
        if (out_len) *out_len = rgb.size();
        auto* buf = new uint8_t[rgb.size()];
        std::memcpy(buf, rgb.data(), rgb.size());
        return buf;
    } catch (const std::exception& e) {
        vf::moss::write_error(error, capacity, e.what());
    } catch (...) {
        vf::moss::write_error(error, capacity, "Unknown error extracting MOSS RGB frame");
    }
    return nullptr;
}

extern "C" void vf_moss_free_u8_buf(uint8_t* ptr) noexcept {
    delete[] ptr;
}

extern "C" float* vf_moss_run_take_frame_f32(
    void* run,
    uint32_t* out_width,
    uint32_t* out_height,
    size_t* out_len,
    char* error,
    size_t capacity) noexcept {
    try {
        auto* rh = static_cast<vf::moss::NativeMossRunHandle*>(run);
        int h = 0, w = 0;
        auto rgb = vf::moss::extract_rgb_f32(rh->run.image(), h, w);
        if (out_width) *out_width = static_cast<uint32_t>(w);
        if (out_height) *out_height = static_cast<uint32_t>(h);
        if (out_len) *out_len = rgb.size();
        auto* buf = new float[rgb.size()];
        std::memcpy(buf, rgb.data(), rgb.size() * sizeof(float));
        return buf;
    } catch (const std::exception& e) {
        vf::moss::write_error(error, capacity, e.what());
    } catch (...) {
        vf::moss::write_error(error, capacity, "Unknown error extracting MOSS FP32 frame");
    }
    return nullptr;
}

extern "C" int vf_moss_run_write_outputs(
    void* run,
    const char* output_png,
    const char* dump_path,
    vf::moss::Receipt* out_receipt,
    char* error,
    size_t capacity) noexcept {
    try {
        auto* rh = static_cast<vf::moss::NativeMossRunHandle*>(run);
        int h = 0, w = 0;
        auto rgb = vf::moss::extract_rgb_u8(rh->run.image(), h, w);
        if (output_png) {
            vf::moss::write_png_rgb(output_png, rgb, h, w);
        }
        if (dump_path) {
            std::unordered_map<std::string, vf::Array> dump;
            dump.emplace("noise", rh->noise);
            dump.emplace("positive", rh->positive_encoded);
            if (rh->negative_encoded) {
                dump.emplace("negative", *rh->negative_encoded);
            }
            if (rh->run.flow_cond_0()) {
                dump.emplace("flow_cond_0", *rh->run.flow_cond_0());
            }
            if (rh->run.flow_uncond_0()) {
                dump.emplace("flow_uncond_0", *rh->run.flow_uncond_0());
            }
            dump.emplace("latent", vf::mx::transpose(rh->run.latent(), {0, 3, 1, 2}));
            dump.emplace("image", rh->run.image());
            vf::mx::save_safetensors(dump_path, dump);
        }
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - rh->started;
        if (out_receipt) {
            *out_receipt = vf::moss::build_receipt(
                rh->run, rh->requested_precision, elapsed.count());
        }
        return 0;
    } catch (const std::exception& e) {
        vf::moss::write_error(error, capacity, e.what());
    } catch (...) {
        vf::moss::write_error(error, capacity, "Unknown error writing MOSS outputs");
    }
    return 1;
}
