#include "moss.hpp"
#include "moss_cache.hpp"
#include "moss_nax_proj.hpp"

#include <CoreFoundation/CoreFoundation.h>
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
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
    int32_t skip_unconditional;
    DenoiseRoute route;
    Precision precision;
    size_t fp32_edge_steps;
    float cache_delta;
    bool experimental_d1c;
};

Weights load(const char* path, std::string_view prefix = {}) {
    auto [tensors, metadata] = mx::load_safetensors(path);
    Weights weights;
    for (auto& [name, tensor] : tensors) {
        if (name.starts_with(prefix)) {
            weights.tensors.emplace(name, std::move(tensor));
        }
    }
    return weights;
}

bool is_block_weight(std::string_view name) {
    return name.starts_with("layers.")
        && (name.ends_with(".proj.qkv.weight") || name.ends_with(".proj.o.weight")
            || name.ends_with(".proj.ffn_up_gate.weight") || name.ends_with(".proj.ffn_down.weight"));
}

bool supports_bf16_projections(const Weights& weights) {
    size_t count = 0;
    for (const auto& [name, weight] : weights.tensors) {
        if (is_block_weight(name)) {
            if (weight.dtype() != mx::bfloat16 || weight.ndim() != 2
                || weights.has(name.substr(0, name.size() - 7) + ".scales")) {
                return false;
            }
            ++count;
        }
    }
    return count == 42 * 4;
}

void materialize_dit_weights(Weights& weights, bool timing) {
    size_t count = 0;
    size_t original_bytes = 0;
    size_t resident_bytes = 0;
    for (auto& [name, weight] : weights.tensors) {
        if (!is_block_weight(name)) {
            continue;
        }
        if (weight.dtype() != mx::bfloat16 || weight.ndim() != 2) {
            throw std::runtime_error("FP32 residency expects dense BF16 MOSS block weights");
        }
        original_bytes += weight.size() * weight.itemsize();
        auto converted = mx::astype(weight, mx::float32);
        mx::eval(converted);
        if (converted.buffer().raw_ptr() == weight.buffer().raw_ptr() || !converted.inputs().empty()) {
            throw std::runtime_error("FP32 MOSS weight did not acquire independent storage");
        }
        resident_bytes += converted.size() * converted.itemsize();
        weight = std::move(converted);
        ++count;
    }
    if (count != 42 * 4) {
        throw std::runtime_error("FP32 residency expects 168 MOSS block weights");
    }
    if (timing) {
        std::fprintf(stderr, "moss_fp32_weights count=%zu source_bytes=%zu resident_bytes=%zu\n",
                     count, original_bytes, resident_bytes);
    }
}

uint64_t host_memory_bytes() {
    uint64_t memsize = 0;
    size_t len = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) != 0) {
        return 0;
    }
    return memsize;
}

std::vector<uint8_t> extract_rgb_u8(const Array& image, int& h, int& w) {
    h = image.shape(1);
    w = image.shape(2);
    const auto rgb = mx::contiguous(mx::astype(255.0f * image, mx::uint8));
    mx::eval(rgb);
    const auto* data = rgb.data<uint8_t>();
    const size_t nbytes = static_cast<size_t>(w) * h * 3;
    return std::vector<uint8_t>(data, data + nbytes);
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

Array initial_noise(const Output& r, int h, int w) {
    const mx::Shape expected{1, 128, h, w};
    if (!r.noise) {
        return mx::random::normal(expected, mx::float32, mx::random::key(r.seed));
    }
    auto [tensors, metadata] = mx::load_safetensors(r.noise);
    auto it = tensors.find("noise");
    if (it == tensors.end() || it->second.shape() != expected || it->second.dtype() != mx::float32) {
        throw std::runtime_error("noise must be a float32 tensor of shape [1, 128, height/16, width/16]");
    }
    return it->second;
}

bool enabled(const char* name, bool default_value = false) {
    const char* value = std::getenv(name);
    return value ? std::string_view(value) == "1" : default_value;
}

struct Residuals {
    std::optional<Array> positive;
    std::optional<Array> negative;
};

class ResidualHistory {
public:
    void record(size_t step, Residuals residuals, const Array& latent) {
        if (samples_.size() == cache_samples) {
            samples_.pop_back();
        }
        if (residuals.negative) {
            mx::eval(latent, *residuals.positive, *residuals.negative);
        } else {
            mx::eval(latent, *residuals.positive);
        }
        samples_.push_front({step, std::move(residuals)});
    }

    bool ready(size_t step, size_t steps) const {
        return !samples_.empty() && may_predict(step, steps, samples_.size(), samples_.front().step);
    }

    Residuals predict(size_t step) const {
        const auto& [t0, f0] = samples_[0];
        const auto& [t1, f1] = samples_[1];
        const auto& [t2, f2] = samples_[2];
        Residuals predicted;
        predicted.positive = extrapolate(*f0.positive, *f1.positive, *f2.positive, t0, t1, t2, step);
        if (f0.negative) {
            predicted.negative = extrapolate(*f0.negative, *f1.negative, *f2.negative, t0, t1, t2, step);
        }
        return predicted;
    }

    bool within_delta(const Residuals& predicted, float limit, bool paired) const {
        const auto& last = samples_.front().residuals;
        const auto within = [limit](const Array& forecast, const Array& reference, int branches) {
            const auto delta = mx::reshape(forecast - reference, {branches, -1});
            const auto base = mx::reshape(reference, {branches, -1});
            const auto relative = mx::sqrt(mx::mean(mx::square(delta), 1))
                / mx::maximum(mx::sqrt(mx::mean(mx::square(base), 1)), Array(1e-6f));
            return mx::all(relative <= limit).item<bool>();
        };
        return within(*predicted.positive, *last.positive, paired ? 2 : 1)
            && (!predicted.negative || within(*predicted.negative, *last.negative, 1));
    }

private:
    struct Sample {
        size_t step;
        Residuals residuals;
    };
    std::deque<Sample> samples_;
};

double percentile(std::span<const double> sorted, double fraction) {
    if (sorted.empty()) {
        return 0.0;
    }
    const double index = fraction * (sorted.size() - 1);
    const size_t low = static_cast<size_t>(index);
    return std::lerp(sorted[low], sorted[std::min(low + 1, sorted.size() - 1)], index - low);
}

void generate(const Request& r) {
    mx::set_default_device(mx::Device::gpu);
    mx::set_cache_limit(4ULL * 1024 * 1024 * 1024);
    using Clock = std::chrono::steady_clock;
    const bool timing = enabled("VESPERFORGE_MOSS_TIMING");
    const auto steps = r.sigma_count - 1;
    const bool env_sequential = enabled("VESPERFORGE_MOSS_SEQUENTIAL", false);
    const bool env_bf16_trunk = r.route == DenoiseRoute::environment
        && enabled("VESPERFORGE_MOSS_BF16_TRUNK", false);
    const DenoiseOptions options{
        enabled("VESPERFORGE_MOSS_COMPILED_SITU", true),
        enabled("VESPERFORGE_MOSS_COMPILED_RESIDUAL", true),
        enabled("VESPERFORGE_MOSS_ASYNC_BLOCKS", true),
        env_bf16_trunk,
        enabled("VESPERFORGE_MOSS_NAX_KEEP_O_FP32", true),
    };
    const bool enough_mem_for_precast = host_memory_bytes() >= (64ULL * 1024 * 1024 * 1024);
    bool paired = false;
    bool precast_f32 = false;
    if (r.route == DenoiseRoute::environment) {
        if (env_sequential || env_bf16_trunk) {
            paired = false;
            precast_f32 = false;
        } else {
            paired = enabled("VESPERFORGE_MOSS_PAIRED_CFG", true);
            precast_f32 = enabled("VESPERFORGE_MOSS_PRECAST_FP32", enough_mem_for_precast && paired);
            if (precast_f32) {
                paired = true;
            }
        }
    } else {
        paired = r.route != DenoiseRoute::sequential;
        precast_f32 = r.route == DenoiseRoute::paired_precast;
    }
    if ((paired || precast_f32) && options.bf16_trunk) {
        throw std::runtime_error("MOSS bf16_trunk cannot be combined with paired or precast routes");
    }
    const auto report_seconds = [timing](const char* stage, Clock::time_point start) {
        if (timing) {
            const std::chrono::duration<double> elapsed = Clock::now() - start;
            std::fprintf(stderr, "moss_timing %s %.9f\n", stage, elapsed.count());
        }
    };
    if (timing) {
        std::fprintf(stderr, "moss_config compiled_situ=%d compiled_residual=%d\n",
                     options.compiled_situ, options.compiled_residual);
        std::fprintf(stderr, "moss_routes paired_cfg=%d precast_f32=%d async_blocks=%d bf16_trunk=%d nax_keep_o_fp32=%d\n",
                     paired, precast_f32, options.async_blocks, options.bf16_trunk, options.nax_keep_o_fp32);
    }
    const auto text_start = Clock::now();
    const int h = r.height / 16, width = r.width / 16;
    Array positive(0.0f), negative(0.0f);
    std::fprintf(stderr, "MOSS text encoder\n");
    {
        const auto w = load(r.text_encoder, "model.language_model.");
        positive = encode(w, {r.positive_ids, r.positive_length});
        if (r.guidance != 1.0f) {
            const bool identical_prompts = r.positive_length == r.negative_length
                && std::equal(r.positive_ids, r.positive_ids + r.positive_length, r.negative_ids);
            if (identical_prompts) {
                negative = positive;
                mx::eval(positive);
            } else {
                negative = encode(w, {r.negative_ids, r.negative_length});
                mx::eval(positive, negative);
            }
        } else {
            mx::eval(positive);
        }
    }

    report_seconds("text_encoder", text_start);
    if (timing) {
        std::fprintf(stderr, "moss_model_load text_encoder\n");
    }

    std::optional<Weights> dit_weights, vae_weights;
    std::optional<Denoiser> cond, uncond;
    // Uncertified legacy D1c (BF16 output) stays behind explicit --experimental-d1c-bf16.
    // Single-rounding Metal 4 NAX BF16xBF16->FP32 fast track activates on --precision fast
    // or VESPERFORGE_MOSS_NAX_F32_OUT=1 when NAX is available.
    const bool explicit_precast = r.route == DenoiseRoute::paired_precast;
    bool use_d1c = r.experimental_d1c && r.precision != Precision::exact && !explicit_precast
        && !options.bf16_trunk && r.fp32_edge_steps <= (steps - 1) / 2;
    bool use_nax_f32_out = enabled("VESPERFORGE_MOSS_NAX_F32_OUT", r.precision == Precision::fast)
        && !use_d1c && !options.bf16_trunk && r.fp32_edge_steps <= (steps - 1) / 2;
    AsyncPngWriter png_writer;
    for (size_t index = 0; index < r.output_count; ++index) {
        const Output& output = r.outputs[index];
        const auto image_start = index == 0 ? text_start : Clock::now();
        const auto denoise_start = Clock::now();
        const auto noise = initial_noise(output, h, width);
        auto latent = mx::transpose(noise, {0, 2, 3, 1});
        std::unordered_map<std::string, Array> dump;
        if (output.dump) {
            dump.emplace("noise", noise);
            dump.emplace("positive", positive);
            if (r.guidance != 1.0f) {
                dump.emplace("negative", negative);
            }
        }
        DenoiseStats situ_stats;
        auto* stats = timing ? &situ_stats : nullptr;
        std::fprintf(stderr, "MOSS denoise %zu steps\n", steps);
        if (!dit_weights) {
            dit_weights.emplace(load(r.transformer));
            const bool supports_bf16 = supports_bf16_projections(*dit_weights);
            use_d1c = use_d1c && supports_bf16;
            use_nax_f32_out = use_nax_f32_out && supports_bf16
                && nax_proj::available(mx::default_device());
            if (timing) {
                std::fprintf(stderr, "moss_nax_f32_out active=%d keep_o_fp32=%d\n",
                             use_nax_f32_out, options.nax_keep_o_fp32);
            }
            if (precast_f32 && !use_d1c && !use_nax_f32_out && supports_bf16) {
                const auto started = Clock::now();
                materialize_dit_weights(*dit_weights, timing);
                report_seconds("dit_weight_materialization", started);
            }
            cond.emplace(*dit_weights, positive, h, width, options);
            if (r.guidance != 1.0f) {
                uncond.emplace(*dit_weights, negative, h, width, options);
            }
            if (timing) {
                std::fprintf(stderr, "moss_model_load dit\n");
            }
        }
        report_seconds("denoise_setup", denoise_start);

        const bool paired_cfg = paired && uncond.has_value();
        const bool cache_enabled = use_d1c && r.precision == Precision::fast && r.cache_delta >= 0.0f
            && steps > cache_warmup_steps + cache_cooldown_steps;
        ResidualHistory history;
        std::vector<double> step_seconds;
        step_seconds.reserve(steps);
        auto& receipt = r.receipts[index];
        for (size_t i = 0; i < steps; ++i) {
            const auto step_start = Clock::now();
            const float sigma = r.sigmas[i];
            const bool edge_ok = i >= r.fp32_edge_steps && steps - i > r.fp32_edge_steps;
            const bool d1c = use_d1c && edge_ok;
            const bool nax_step = use_nax_f32_out && edge_ok;
            const ProjectionMode proj_mode = nax_step ? ProjectionMode::nax_f32
                : d1c ? ProjectionMode::bf16_d1c : ProjectionMode::fp32;
            const bool collect = cache_enabled && d1c && i >= cache_warmup_steps - cache_samples
                && steps - i > cache_cooldown_steps;
            const auto advance = [&](const Residuals* prediction, Residuals* sample) {
                const StackResidual positive{
                    prediction ? &*prediction->positive : nullptr,
                    sample ? &sample->positive : nullptr};
                auto pair = paired_cfg
                    ? cond->forward_pair(*uncond, latent, sigma, r.skip_unconditional, stats, proj_mode, positive)
                    : std::pair{cond->forward(latent, sigma, -1, stats, proj_mode, positive), Array(0.0f)};
                const auto flow_cond = mx::astype(pair.first, mx::float32);
                if (!paired_cfg && !options.async_blocks) {
                    mx::eval(flow_cond);
                    if (stats) {
                        ++stats->flow_syncs;
                    }
                }
                auto flow = flow_cond;
                if (uncond) {
                    const StackResidual negative{
                        prediction && !paired_cfg ? &*prediction->negative : nullptr,
                        sample ? &sample->negative : nullptr};
                    const auto flow_uncond = mx::astype(
                        paired_cfg ? pair.second
                            : uncond->forward(latent, sigma, r.skip_unconditional, stats, proj_mode, negative),
                        mx::float32);
                    flow = flow_uncond + r.guidance * (flow_cond - flow_uncond);
                    if (output.dump && i == 0) {
                        dump.emplace("flow_uncond_0", mx::transpose(flow_uncond, {0, 3, 1, 2}));
                    }
                }
                if (output.dump && i == 0) {
                    dump.emplace("flow_cond_0", mx::transpose(flow_cond, {0, 3, 1, 2}));
                }
                return latent + (r.sigmas[i + 1] - sigma) * flow;
            };

            bool accepted = false;
            if (collect && history.ready(i, steps)) {
                const auto prediction = history.predict(i);
                if (r.cache_delta < 0.0f || history.within_delta(prediction, r.cache_delta, paired_cfg)) {
                    auto next = advance(&prediction, nullptr);
                    if (mx::all(mx::isfinite(next)).item<bool>()) {
                        latent = std::move(next);
                        ++receipt.cached_steps;
                        accepted = true;
                    }
                }
                receipt.probe_fallbacks += !accepted;
            }
            if (!accepted) {
                Residuals sample;
                latent = advance(nullptr, collect ? &sample : nullptr);
                if (collect) {
                    history.record(i, std::move(sample), latent);
                } else {
                    mx::eval(latent);
                }
                ++receipt.full_steps;
                receipt.bf16_steps += (d1c || nax_step);
            }
            const auto seconds = std::chrono::duration<double>(Clock::now() - step_start).count();
            step_seconds.push_back(seconds);
            if (timing) {
                std::fprintf(stderr, "moss_timing denoise_step %.9f\n", seconds);
            }
            std::fprintf(stderr, "MOSS step %zu/%zu\n", i + 1, steps);
        }
        receipt.precision_used = (receipt.cached_steps || (use_nax_f32_out && receipt.bf16_steps))
            ? Precision::fast
            : receipt.bf16_steps ? Precision::auto_ : Precision::exact;
        receipt.first_step_seconds = step_seconds.front();
        const auto steady = std::span(step_seconds).subspan(1);
        std::ranges::sort(steady);
        receipt.steady_p50_seconds = percentile(steady, 0.50);
        receipt.steady_p90_seconds = percentile(steady, 0.90);
        receipt.steady_p95_seconds = percentile(steady, 0.95);
        receipt.steady_p99_seconds = percentile(steady, 0.99);
        if (r.output_count == 1) {
            uncond.reset();
            cond.reset();
            dit_weights.reset();
        }

        report_seconds("denoise_total", denoise_start);
        if (stats) {
            std::fprintf(stderr, "moss_situ_counts fp32_inputs=%zu bf16_inputs=%zu compiled_gpu_outputs=%zu\n",
                         stats->fp32_inputs, stats->bf16_inputs, stats->compiled_gpu_outputs);
            std::fprintf(stderr, "moss_route_counts shared_steps=%zu shared_blocks=%zu isolated_attentions=%zu "
                         "block_syncs=%zu async_evals=%zu flow_syncs=%zu\n",
                         stats->shared_steps, stats->shared_blocks, stats->isolated_attentions,
                         stats->block_syncs, stats->async_evals, stats->flow_syncs);
            std::fprintf(stderr, "moss_mixed_projection_counts bf16_projections=%zu nax_f32_projections=%zu\n",
                         stats->bf16_projections, stats->nax_f32_projections);
        }

        const auto vae_start = Clock::now();
        std::fprintf(stderr, "MOSS VAE decoder\n");
        if (!vae_weights) {
            vae_weights.emplace(load(r.vae));
            if (timing) {
                std::fprintf(stderr, "moss_model_load vae\n");
            }
        }
        const auto image = decode_image(*vae_weights, latent);
        mx::eval(image);
        report_seconds("vae_decoder", vae_start);
        const auto png_start = Clock::now();
        int img_h = 0, img_w = 0;
        auto rgb = extract_rgb_u8(image, img_h, img_w);
        if (r.output_count > 1 && index + 1 < r.output_count) {
            png_writer.submit(output.output, std::move(rgb), img_h, img_w);
        } else {
            png_writer.finish();
            write_png_rgb(output.output, rgb, img_h, img_w);
        }
        report_seconds("write_png", png_start);
        if (output.dump) {
            const auto dump_start = Clock::now();
            dump.emplace("latent", mx::transpose(latent, {0, 3, 1, 2}));
            dump.emplace("image", image);
            mx::save_safetensors(output.dump, dump);
            report_seconds("write_dump", dump_start);
        }
        const std::chrono::duration<double> elapsed = Clock::now() - image_start;
        receipt.seconds = elapsed.count();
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
        if (capacity) {
            std::snprintf(error, capacity, "%s", exception.what());
        }
    } catch (...) {
        if (capacity) {
            std::snprintf(error, capacity, "%s", "Unknown MOSS inference error");
        }
    }
    return 1;
}
