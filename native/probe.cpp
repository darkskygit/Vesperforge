// Kernel probe for `vesperforge probe`.
//
// Each call runs one group of variants that share synthetic inputs. Every variant first
// runs once and is checked against a reference. A variant that passes then runs one
// discarded warmup and `hot` timed rounds. Rounds alternate the variant order. The probe
// calls the same stateless kernel entry points the engine uses and holds no state across
// calls. Inputs come from fixed seeds. Nothing here reads routing switches or changes
// global MLX settings other than the memory limit of the calling process.

#include "stream_sync.hpp"
#include "attention.hpp"
#include "deepseek41_gptq.hpp"
#include "flash_decode_moe.hpp"
#include "flash_hc_bulk.hpp"
#include "flash_prefill_moe.hpp"
#include "flash_prefill_pipeline.hpp"
#include "gdn_native.hpp"
#include "gguf_repack.hpp"
#include "metal41_nax.hpp"
#include "nax_verify_qmv.hpp"
#include "qsa_block_keys.hpp"
#include "qsa_native.hpp"
#include "row_exact_qmv.hpp"

#include <mlx/backend/metal/device.h>
#include <mlx/mlx.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <optional>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace vf::probe {
namespace {

namespace mx = mlx::core;
namespace ad = vf::attention_detail;
namespace hc = vf::flash_hc_bulk;
namespace mo = vf::flash_decode_moe;
namespace qs = vf::qsa_native;
using Array = mx::array;
using Arrays = std::vector<Array>;

using Emit = void (*)(void*, const char*);

// A variant that cannot run here for a stated reason. Not a failure.
struct Skip {
    std::string reason;
    std::string detail;
};

struct Tolerance {
    float atol;
    float rtol;
};

struct Variant {
    // Builds the timed graph. Throws Skip when the route does not apply to this device or shape.
    std::function<Arrays()> run;
    // Reference outputs, or empty to check finiteness only.
    std::function<Arrays()> reference{};
    // Slices the run outputs to the part the reference covers.
    std::function<Arrays(const Arrays&)> view{};
    Tolerance tolerance{0.0f, 0.0f};
    // Runs before each call outside the timed window.
    std::function<void()> prepare{};
    // Stops the clock before the completion fence, for a case that times submission only.
    bool fence_untimed = false;
};

class Out {
public:
    Out(Emit emit, void* context) : emit_(emit), context_(context) {}
    template <class... T>
    void line(const T&... parts) {
        std::ostringstream text;
        text.precision(9);
        bool first = true;
        ((text << (first ? "" : " ") << parts, first = false), ...);
        emit_(context_, text.str().c_str());
    }

private:
    Emit emit_;
    void* context_;
};

mx::Dtype dtype_of(int64_t code) {
    switch (code) {
    case 0: return mx::bfloat16;
    case 1: return mx::float16;
    case 2: return mx::float32;
    }
    throw std::invalid_argument("unknown dtype code");
}

std::string one_line(std::string text) {
    std::replace(text.begin(), text.end(), '\n', ' ');
    std::replace(text.begin(), text.end(), '\r', ' ');
    return text.substr(0, 400);
}

// Normal values with a fixed seed per call site.
Array normal(const mx::Shape& shape, int seed, mx::Dtype dtype = mx::bfloat16, float scale = 0.04f) {
    auto a = mx::astype(mx::random::normal(shape, mx::float32, 0.0f, scale, mx::random::key(seed)), dtype);
    mx::eval(a);
    return a;
}

// Synthetic affine weights: random codes with small finite scales and biases.
Arrays packed(const mx::Shape& shape, int group, int bits, mx::Dtype dtype, int seed) {
    mx::Shape codes = shape;
    codes.back() = shape.back() * bits / 32;
    mx::Shape affine = shape;
    affine.back() = shape.back() / group;
    auto w = mx::random::bits(codes, 4, mx::random::key(seed));
    auto scales = mx::full(affine, 0.001f, dtype);
    auto biases = mx::full(affine, -0.001f * float(1 << (bits - 1)), dtype);
    mx::eval(w, scales, biases);
    return {w, scales, biases};
}

// A synthetic GGUF block stream repacked by the engine's resident repacker.
Arrays gguf(const mx::Shape& shape, int group, int bits, int seed) {
    using namespace vf::gguf;
    const auto encoding = bits == 8 ? Encoding::q6_k : shape.back() % 256 ? Encoding::q4_0 : Encoding::q4_k;
    const auto format = layout(encoding);
    std::unique_ptr<FILE, decltype(&fclose)> file(std::tmpfile(), fclose);
    if (!file) {
        throw std::runtime_error("cannot create a temporary file");
    }
    std::mt19937 random(seed);
    std::vector<uint8_t> row(shape.back() / format.columns * format.bytes);
    for (size_t n = 0; n < num_rows(shape); ++n) {
        for (auto& byte : row) {
            byte = uint8_t(random());
        }
        // Keep the block scales small and finite.
        for (int i = 0; i < int(row.size()); i += format.bytes) {
            const int scale = i + (bits == 8 ? 208 : 0);
            row[scale] = 0;
            row[scale + 1] = bits == 8 ? 1 : 8;
            if (encoding == Encoding::q4_k) {
                row[i + 2] = 0;
                row[i + 3] = 10;
            }
        }
        if (fwrite(row.data(), 1, row.size(), file.get()) != row.size()) {
            throw std::runtime_error("short write");
        }
    }
    fflush(file.get());
    auto w = repack(fileno(file.get()), 0, shape, shape, encoding, false);
    if (w.group != group || w.bits != bits || !w.scales || !w.biases) {
        throw std::invalid_argument("GGUF repack produced another affine layout");
    }
    Arrays out{w.weight, *w.scales, *w.biases};
    mx::eval(out);
    return out;
}

double elapsed_ns(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count();
}

double timed(const Variant& variant, Arrays* keep = nullptr) {
    if (variant.prepare) {
        variant.prepare();
    }
    // Work left by setup or by the previous call stays out of the timed window.
    mx::synchronize();
    const auto& run = variant.run;
    const auto start = std::chrono::steady_clock::now();
    auto out = run();
    if (!out.empty()) {
        mx::eval(out);
    }
    double ns = elapsed_ns(start);
    mx::synchronize();
    if (!variant.fence_untimed) {
        ns = elapsed_ns(start);
    }
    if (keep) {
        *keep = std::move(out);
    }
    return ns;
}

Array bits_of(const Array& a) {
    switch (mx::size_of(a.dtype())) {
    case 2: return mx::view(a, mx::uint16);
    case 4: return mx::view(a, mx::uint32);
    }
    return a;
}

uint64_t differing(const Array& a, const Array& b) {
    auto count = mx::sum(mx::astype(mx::not_equal(bits_of(a), bits_of(b)), mx::uint32), false);
    return mx::astype(count, mx::uint64).item<uint64_t>();
}

// Whether every value is finite. Slices of 16M values keep the temporary buffers small.
bool all_finite(const Array& a) {
    constexpr int64_t slice = int64_t{1} << 24;
    const auto flat = mx::flatten(a);
    const int64_t size = flat.size();
    for (int64_t start = 0; start < size; start += slice) {
        const int stop = int(std::min(size, start + slice));
        auto part = mx::slice(flat, {int(start)}, {stop});
        if (!mx::all(mx::isfinite(mx::astype(part, mx::float32))).item<bool>()) {
            return false;
        }
    }
    return true;
}

// Checks that every output value is finite and that the part the reference covers matches
// it. Emits one check line and returns whether it passed.
bool check(Out& out, int index, const Variant& variant, const Arrays& outputs) {
    bool finite = true;
    uint64_t elements = 0;
    for (const auto& output : outputs) {
        finite = finite && all_finite(output);
        elements += output.size();
    }
    Arrays actual = variant.view ? variant.view(outputs) : outputs;
    Arrays expected = variant.reference ? variant.reference() : Arrays{};
    double max_abs = 0.0;
    double max_ref = 0.0;
    uint64_t bit_diff = 0;
    uint64_t covered = 0;
    bool within = true;
    for (size_t i = 0; i < actual.size() && i < expected.size(); ++i) {
        auto a = mx::astype(actual[i], mx::float32);
        auto e = mx::astype(expected[i], mx::float32);
        if (a.shape() != e.shape()) {
            throw std::runtime_error("reference shape differs from the output");
        }
        const double diff = mx::max(mx::abs(a - e)).item<float>();
        const double scale = mx::max(mx::abs(e)).item<float>();
        max_abs = std::max(max_abs, diff);
        max_ref = std::max(max_ref, scale);
        within = within && std::isfinite(diff) && diff <= variant.tolerance.atol + variant.tolerance.rtol * scale;
        covered += actual[i].size();
        if (expected[i].dtype() == actual[i].dtype()) {
            bit_diff += differing(actual[i], expected[i]);
        } else {
            bit_diff += differing(actual[i], mx::astype(expected[i], actual[i].dtype()));
        }
    }
    const bool pass = finite && within;
    out.line("check", index, finite ? 1 : 0, max_abs, max_ref, bit_diff, elements, covered, pass ? 1 : 0);
    return pass;
}

// Runs the variants with the shared protocol: one checked first call, one warmup, then
// `hot` timed rounds in alternating order.
void trial(Out& out, std::vector<Variant>& variants, int hot) {
    std::vector<bool> live(variants.size(), false);
    for (size_t i = 0; i < variants.size(); ++i) {
        try {
            Arrays outputs;
            const double ns = timed(variants[i], &outputs);
            // The first call is published only once its output passed the check.
            if (check(out, int(i), variants[i], outputs)) {
                out.line("first", i, ns);
                live[i] = true;
            } else {
                out.line("fail", i, "check_failed");
            }
        } catch (const Skip& skip) {
            out.line("skip", i, skip.reason, one_line(skip.detail));
        } catch (const std::exception& error) {
            out.line("fail", i, "kernel_error", one_line(error.what()));
        } catch (...) {
            out.line("fail", i, "kernel_error", "unknown exception");
        }
        mx::synchronize();
    }
    for (int round = -1; round < hot; ++round) {
        for (size_t j = 0; j < variants.size(); ++j) {
            const size_t i = (round + 2) % 2 ? variants.size() - 1 - j : j;
            if (!live[i]) {
                continue;
            }
            try {
                const double ns = timed(variants[i]);
                if (round >= 0) {
                    out.line("hot", i, ns);
                }
            } catch (const Skip& skip) {
                out.line("skip", i, skip.reason, one_line(skip.detail));
                live[i] = false;
            } catch (const std::exception& error) {
                out.line("fail", i, "kernel_error", one_line(error.what()));
                live[i] = false;
            } catch (...) {
                out.line("fail", i, "kernel_error", "unknown exception");
                live[i] = false;
            }
        }
    }
}

using Spec = std::vector<int64_t>;

// Expert ids for `rows` tokens with `top` experts each. A skewed batch sends four of
// every five tokens to the first eighth of the experts.
std::vector<uint32_t> expert_ids(int rows, int top, int experts, bool skew, bool sorted) {
    std::vector<uint32_t> ids(size_t(rows) * top);
    for (int i = 0; i < rows * top; ++i) {
        const int bank = skew && (i / top) % 5 ? experts / 8 : experts;
        ids[i] = uint32_t((i * 137) % bank);
    }
    if (sorted) {
        std::sort(ids.begin(), ids.end());
    }
    return ids;
}

// Reference attention in FP32 for `count` query rows starting at `first`. Query row r of M
// sits at position L - M + r and sees keys up to that position.
Array attention_reference(const Array& q, const Array& k, const Array& v, float scale, int first, int count) {
    const int heads = q.shape(1), rows = q.shape(2), dim = q.shape(3);
    const int length = k.shape(2), kv_heads = k.shape(1), gqa = heads / kv_heads;
    auto query = mx::astype(mx::slice(q, {0, 0, first, 0}, {1, heads, first + count, dim}), mx::float32);
    query = mx::reshape(query, {1, kv_heads, gqa * count, dim});
    auto scores = mx::matmul(query, mx::swapaxes(mx::astype(k, mx::float32), 2, 3)) * scale;
    scores = mx::reshape(scores, {1, kv_heads, gqa, count, length});
    auto position = mx::reshape(mx::arange(length - rows + first, length - rows + first + count, 1, mx::int32),
                                {1, 1, 1, count, 1});
    auto key = mx::reshape(mx::arange(length, mx::int32), {1, 1, 1, 1, length});
    scores = mx::where(mx::less_equal(key, position), scores, Array(-INFINITY));
    auto weights = mx::reshape(mx::softmax(scores, -1, true), {1, kv_heads, gqa * count, length});
    auto out = mx::matmul(weights, mx::astype(v, mx::float32));
    return mx::reshape(out, {1, heads, count, dim});
}

// One memory pass over `group[0]` MiB of FP32: 0 reads it, 1 reads and writes it, 2 gathers
// its 4 KiB rows in a random order.
void run_mem(Out& out, const Spec& group, const std::vector<Spec>&, int hot) {
    const int count = int((group.at(0) << 20) / 4);
    const int op = int(group.at(1));
    std::vector<Variant> variants;
    Array x(0.0f), ids(0u);
    if (op == 2) {
        const int rows = count / 1024;
        std::vector<uint32_t> order(rows);
        for (int i = 0; i < rows; ++i) {
            order[i] = uint32_t(i);
        }
        std::shuffle(order.begin(), order.end(), std::mt19937(456));
        ids = Array(order.data(), {rows}, mx::uint32);
        x = mx::reshape(mx::arange(count, mx::float32), {rows, 1024});
    } else {
        x = mx::full({count}, 1.0f, mx::float32);
    }
    mx::eval(x, ids);
    switch (op) {
    case 0:
        variants.push_back({[&] { return Arrays{mx::sum(x)}; },
                            [&] { return Arrays{Array(float(count))}; }, nullptr, {0.0f, 1e-4f}});
        break;
    case 1:
        // Every 1024th element, so the check adds no full-size buffers.
        variants.push_back({[&] { return Arrays{x * 1.01f}; }, [] { return Arrays{Array(0.0f)}; },
                            [count](const Arrays& y) {
                                auto sample = mx::slice(y[0], {0}, {count}, {1024});
                                return Arrays{mx::max(mx::abs(sample - 1.01f))};
                            },
                            {1e-6f, 0.0f}});
        break;
    case 2:
        variants.push_back({[&] { return Arrays{mx::take(x, ids, 0)}; },
                            [&] { return Arrays{mx::take(mx::flatten(x), ids * uint32_t(1024))}; },
                            [](const Arrays& y) {
                                return Arrays{mx::flatten(mx::slice(y[0], {0, 0}, {y[0].shape(0), 1}))};
                            },
                            {0.0f, 0.0f}});
        break;
    default:
        throw std::invalid_argument("unknown memory operation");
    }
    trial(out, variants, hot);
}

void run_gemm(Out& out, const Spec& group, const std::vector<Spec>&, int hot) {
    const int n = int(group.at(0));
    const auto dtype = dtype_of(group.at(1));
    auto a = normal({n, n}, 11, dtype), b = normal({n, n}, 12, dtype);
    const float tolerance = dtype == mx::float32 ? 1e-3f : dtype == mx::float16 ? 5e-3f : 2e-2f;
    std::vector<Variant> variants{{
        [&] { return Arrays{mx::matmul(a, b)}; },
        [&] {
            return Arrays{mx::matmul(mx::astype(mx::slice(a, {0, 0}, {16, n}), mx::float32), mx::astype(b, mx::float32))};
        },
        [n](const Arrays& y) { return Arrays{mx::slice(y[0], {0, 0}, {16, n})}; },
        {0.0f, tolerance}}};
    trial(out, variants, hot);
}

void run_qmm(Out& out, const Spec& group, const std::vector<Spec>& specs, int hot) {
    const int n = int(group.at(0)), k = int(group.at(1)), g = int(group.at(2)), b = int(group.at(3));
    const auto dtype = dtype_of(group.at(4));
    const auto w = packed({n, k}, g, b, dtype, 21);
    auto dense = mx::astype(mx::dequantize(w[0], w[1], w[2], g, b), mx::float32);
    mx::eval(dense);
    std::vector<Array> inputs;
    for (const auto& spec : specs) {
        inputs.push_back(normal({int(spec.at(0)), k}, 22 + int(spec.at(0)), dtype));
    }
    std::vector<Variant> variants;
    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& x = inputs[i];
        const int check_rows = std::min(x.shape(0), 16);
        variants.push_back({
            [&, x] { return Arrays{mx::quantized_matmul(x, w[0], w[1], w[2], true, g, b)}; },
            [&, x, check_rows] {
                return Arrays{mx::matmul(mx::astype(mx::slice(x, {0, 0}, {check_rows, k}), mx::float32),
                                         mx::transpose(dense))};
            },
            [n, check_rows](const Arrays& y) { return Arrays{mx::slice(y[0], {0, 0}, {check_rows, n})}; },
            {0.0f, 2e-2f}});
    }
    trial(out, variants, hot);
}

void run_gather(Out& out, const Spec& group, const std::vector<Spec>& specs, int hot) {
    const int e = int(group.at(0)), n = int(group.at(1)), k = int(group.at(2)), top = int(group.at(3));
    const int g = int(group.at(4)), b = int(group.at(5));
    const auto w = packed({e, n, k}, g, b, mx::bfloat16, 31);
    struct Input {
        Array x;
        Array ids;
    };
    // Variants with the same row count share one activation tensor.
    std::map<int, Array> activations;
    std::vector<Input> inputs;
    for (const auto& spec : specs) {
        const int rows = int(spec.at(0));
        auto host = expert_ids(rows, top, e, spec.at(1) != 0, spec.at(2) != 0);
        auto ids = Array(host.data(), {rows * top}, mx::uint32);
        auto found = activations.find(rows);
        if (found == activations.end()) {
            found = activations.emplace(rows, normal({rows * top, 1, k}, 32 + rows)).first;
        }
        mx::eval(ids);
        inputs.push_back({found->second, ids});
    }
    std::vector<Variant> variants;
    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& in = inputs[i];
        const bool sorted = specs[i].at(2) != 0;
        variants.push_back({
            [&, x = in.x, ids = in.ids, sorted] {
                return Arrays{mx::gather_qmm(x, w[0], w[1], w[2], std::nullopt, ids, true, g, b, "affine",
                                             std::nullopt, sorted)};
            },
            [&, x = in.x, ids = in.ids] {
                const int rows = std::min(8, ids.shape(0));
                auto chosen = mx::slice(ids, {0}, {rows});
                auto dense = mx::astype(mx::dequantize(mx::take(w[0], chosen, 0), mx::take(w[1], chosen, 0),
                                                       mx::take(w[2], chosen, 0), g, b), mx::float32);
                auto xs = mx::astype(mx::slice(x, {0, 0, 0}, {rows, 1, k}), mx::float32);
                return Arrays{mx::matmul(xs, mx::swapaxes(dense, 1, 2))};
            },
            [n, ids = in.ids](const Arrays& y) {
                const int rows = std::min(8, ids.shape(0));
                return Arrays{mx::slice(y[0], {0, 0, 0}, {rows, 1, n})};
            },
            {0.0f, 2e-2f}});
    }
    trial(out, variants, hot);
}

void run_sdpa(Out& out, const Spec& group, const std::vector<Spec>&, int hot) {
    const int h = int(group.at(0)), m = int(group.at(1)), length = int(group.at(2));
    const auto dtype = dtype_of(group.at(3));
    auto q = normal({1, h, m, 256}, 41, dtype, 0.5f), k = normal({1, 2, length, 256}, 42, dtype, 0.5f),
         v = normal({1, 2, length, 256}, 43, dtype, 0.5f);
    const int count = std::min(m, 8);
    std::vector<Variant> variants{{
        [&] { return Arrays{mx::fast::scaled_dot_product_attention(q, k, v, 1.0f / 16, -1, m > 1 ? "causal" : "")}; },
        [&] { return Arrays{attention_reference(q, k, v, 1.0f / 16, m - count, count)}; },
        [h, m, count](const Arrays& y) { return Arrays{mx::slice(y[0], {0, 0, m - count, 0}, {1, h, m, 256})}; },
        {2e-3f, 2e-2f}}};
    trial(out, variants, hot);
}

void run_gdn(Out& out, const Spec& group, const std::vector<Spec>& specs, int hot) {
    const int hv = int(group.at(0)), m = int(group.at(1));
    auto q = normal({1, m, 16, 128}, 51), k = normal({1, m, 16, 128}, 52), v = normal({1, m, hv, 128}, 53);
    auto decay = mx::full({1, m, hv}, 0.95f, mx::float32);
    auto beta = mx::full({1, m, hv}, 0.5f, mx::bfloat16);
    auto state = normal({1, hv, 128, 128}, 54, mx::float32);
    mx::eval(decay, beta);
    // Reference: the engine's FP32 per-channel scan, which keeps the checkpoint recurrence.
    auto reference = [&] { return ad::delta_scan(q, k, v, decay, beta, state, false); };
    std::vector<Variant> variants;
    for (const auto& spec : specs) {
        switch (spec.at(0)) {
        case 0:
            variants.push_back({[&] { return mx::fast::gated_delta_update(q, k, v, decay, beta, state); },
                                reference, nullptr, {2e-3f, 2e-2f}});
            break;
        case 1:
            variants.push_back({reference, nullptr, nullptr, {}});
            break;
        case 2:
            variants.push_back({[&] {
                                    if (!vf::gdn::tb12_eligible(q, k, v, decay, beta, state)) {
                                        throw Skip{"shape_unsupported", "TB12 needs 64 to 4096 rows"};
                                    }
                                    return vf::gdn::tb12(q, k, v, decay, beta, state);
                                },
                                reference, nullptr, {2e-3f, 2e-2f}});
            break;
        default:
            throw std::invalid_argument("unknown GDN variant");
        }
    }
    trial(out, variants, hot);
}

void run_sched(Out& out, const Spec&, const std::vector<Spec>& specs, int hot) {
    auto x = normal({32}, 61, mx::float32);
    std::vector<Variant> variants;
    for (const auto& spec : specs) {
        switch (spec.at(0)) {
        case 0:  // Synchronize with nothing queued.
            variants.push_back({[] {
                                    mx::synchronize();
                                    return Arrays{};
                                },
                                nullptr, nullptr, {}, nullptr, true});
            break;
        case 1:  // One tiny kernel and its completion fence.
            variants.push_back({[&] { return Arrays{x * 1.01f}; }, nullptr, nullptr, {}});
            break;
        case 2:  // Submission of one tiny kernel without waiting, from an idle queue.
            variants.push_back({[&] {
                                    vf::async_eval(x * 1.01f);
                                    return Arrays{};
                                },
                                nullptr, nullptr, {}, [] { mx::synchronize(); }, true});
            break;
        case 3: {  // 48 dependent tiny kernels, submitted every `group`.
            const int group = int(spec.at(1));
            variants.push_back({[&, group] {
                                    auto z = x;
                                    for (int i = 0; i < 48; ++i) {
                                        z = z * 1.01f;
                                        if ((i + 1) % group == 0 && group < 48) {
                                            vf::async_eval(z);
                                        }
                                    }
                                    return Arrays{z};
                                },
                                nullptr, nullptr, {}});
            break;
        }
        case 4:  // Release of a 16 MiB cached buffer.
            variants.push_back({[] {
                                    mx::clear_cache();
                                    return Arrays{};
                                },
                                nullptr, nullptr, {}, [] {
                                    {
                                        auto z = mx::arange(4 << 20, mx::float32);
                                        mx::eval(z);
                                    }
                                    mx::synchronize();
                                },
                                true});
            break;
        default:
            throw std::invalid_argument("unknown scheduling variant");
        }
    }
    trial(out, variants, hot);
}

// Fixed 512-block selections for `rows` query rows after `past` tokens.
Array fixed_picks(const Array& index_q, const Array& index_k, int past) {
    const int rows = index_q.shape(0);
    auto queries = mx::expand_dims(mx::transpose(index_q, {1, 0, 2}), 0);
    auto picks = vf::qsa_block_keys::prefill_tiled_picks(queries, index_k, past);
    auto out = mx::contiguous(mx::astype(mx::reshape(picks, {rows, 512}), mx::int32));
    mx::eval(out);
    return out;
}

struct QsaInputs {
    int rows, length, past;
    Array k, v, index_q, index_k;
};

QsaInputs qsa_inputs(int rows, int length) {
    const int past = length - rows;
    if ((past + 1) / 4 < 512) {
        throw std::invalid_argument("QSA probe shapes need at least 512 visible blocks");
    }
    return {rows, length, past, normal({2, length, 256}, 71, mx::bfloat16, 0.5f),
            normal({2, length, 256}, 72, mx::bfloat16, 0.5f), normal({rows, 4, 128}, 73),
            normal({length / 4, 128}, 74)};
}

// The engine's portable sparse path on the first `count` rows, the reference for every route.
Array qsa_reference(const QsaInputs& in, const Array& q, int count) {
    auto rows = mx::slice(q, {0, 0, 0}, {count, q.shape(1), 256});
    auto index = mx::slice(in.index_q, {0, 0, 0}, {count, 4, 128});
    return ad::sparse_rows(rows, in.k, in.v, index, in.index_k, in.past);
}

constexpr int qsa_check_rows = 8;

// Whether the route's kernel passed its launch probe for this head count. The engine runs
// the same probes once before it routes a layer, so they stay outside the timed calls.
std::optional<Skip> qsa_qualification(int route, int heads) {
    if (route == 2) {
        return std::nullopt;
    }
    if (route == 1 && !mx::metal::is_nax_available()) {
        return Skip{"requires_nax", "the GPU has no neural accelerators"};
    }
    const bool passed = route == 1 ? qs::probe_nax_attention(mx::Device::gpu, heads)
                                   : qs::probe_metal_attention(mx::Device::gpu, mx::bfloat16, heads);
    if (!passed) {
        return Skip{"not_qualified", "the attention kernel did not pass its launch probe"};
    }
    return std::nullopt;
}

void run_qsa_attention(Out& out, const Spec& group, const std::vector<Spec>& specs, int hot) {
    const auto in = qsa_inputs(int(group.at(0)), int(group.at(1)));
    const auto picks = fixed_picks(in.index_q, in.index_k, in.past);
    const auto keys = mx::expand_dims(in.k, 0), values = mx::expand_dims(in.v, 0);
    std::vector<Variant> variants;
    for (const auto& spec : specs) {
        const int route = int(spec.at(0)), heads = int(spec.at(1));
        const auto skip = qsa_qualification(route, heads);
        auto q = normal({in.rows, heads, 256}, 75 + heads, mx::bfloat16, 0.5f);
        auto query = mx::contiguous(mx::expand_dims(mx::transpose(q, {1, 0, 2}), 0));
        mx::eval(query);
        variants.push_back({
            [&, route, skip, query] {
                if (skip) {
                    throw *skip;
                }
                return Arrays{route == 1 ? qs::nax_attention(query, keys, values, picks, in.past)
                                         : qs::metal_attention(query, keys, values, picks, in.past)};
            },
            [&in, q] { return Arrays{qsa_reference(in, q, qsa_check_rows)}; },
            [heads](const Arrays& y) {
                return Arrays{mx::reshape(mx::slice(y[0], {0, 0, 0, 0}, {1, qsa_check_rows, heads, 256}),
                                          {qsa_check_rows, heads, 256})};
            },
            {2e-3f, 3e-2f}});
    }
    trial(out, variants, hot);
}

void run_qsa_rows(Out& out, const Spec& group, const std::vector<Spec>& specs, int hot) {
    const auto in = qsa_inputs(int(group.at(0)), int(group.at(1)));
    std::vector<Variant> variants;
    for (const auto& spec : specs) {
        const int route = int(spec.at(0)), heads = int(spec.at(1));
        const auto skip = qsa_qualification(route, heads);
        auto q = normal({in.rows, heads, 256}, 75 + heads, mx::bfloat16, 0.5f);
        variants.push_back({
            [&, route, skip, q] {
                if (skip) {
                    throw *skip;
                }
                if (route == 2) {
                    return Arrays{ad::sparse_rows(q, in.k, in.v, in.index_q, in.index_k, in.past)};
                }
                return Arrays{qs::rows(q, in.k, in.v, in.index_q, in.index_k, in.past,
                                       route == 1 ? qs::Route::nax : qs::Route::metal)};
            },
            [&in, q] { return Arrays{qsa_reference(in, q, qsa_check_rows)}; },
            [heads](const Arrays& y) { return Arrays{mx::slice(y[0], {0, 0, 0}, {qsa_check_rows, heads, 256})}; },
            {2e-3f, 3e-2f}});
    }
    trial(out, variants, hot);
}

void run_hc(Out& out, const Spec& group, const std::vector<Spec>& specs, int hot) {
    const int h = int(group.at(0)), m = int(group.at(1));
    auto x = normal({m, 4 * h}, 81), weight = normal({4 * h}, 82), gate = normal({m, 4}, 83),
         branch = normal({m, h}, 84);
    // Qualify once before any timed call, as the engine does before it routes a layer.
    const bool passed = hc::qualified(h);
    auto qualified = [passed] {
        if (!passed) {
            throw Skip{"not_qualified", "the fused HC kernel did not pass its exactness probe"};
        }
    };
    auto norm_reference = [&] { return Arrays{hc::reference_norm(x, weight)}; };
    auto write_reference = [&] {
        auto y = hc::reference_write(x, branch, gate);
        return Arrays{y, hc::reference_norm(y, weight)};
    };
    std::vector<Variant> variants;
    for (const auto& spec : specs) {
        switch (spec.at(0)) {
        case 0:
            variants.push_back({[&, qualified] {
                                    qualified();
                                    return Arrays{hc::fused_norm(x, weight)};
                                },
                                norm_reference, nullptr, {1e-3f, 1e-2f}});
            break;
        case 1:
            variants.push_back({norm_reference, nullptr, nullptr, {}});
            break;
        case 2:
            variants.push_back({[&, qualified] {
                                    qualified();
                                    auto y = hc::fused_write(x, branch, gate, weight);
                                    return Arrays{y.residual, y.normed};
                                },
                                write_reference, nullptr, {1e-3f, 1e-2f}});
            break;
        case 3:
            variants.push_back({write_reference, nullptr, nullptr, {}});
            break;
        default:
            throw std::invalid_argument("unknown HC variant");
        }
    }
    trial(out, variants, hot);
}

void run_pipeline(Out& out, const Spec& group, const std::vector<Spec>& specs, int hot) {
    const int h = int(group.at(0)), m = int(group.at(1));
    if (!hc::qualified(h)) {
        std::vector<Variant> variants(specs.size(), Variant{[] () -> Arrays {
            throw Skip{"not_qualified", "the fused HC kernel did not pass its exactness probe"};
        }, nullptr, nullptr, {}});
        trial(out, variants, hot);
        return;
    }
    auto x = normal({m, 4 * h}, 85), weight = normal({4 * h}, 86);
    auto chain = [&](int every) {
        vf::flash_prefill_pipeline::Pipeline pipeline;
        Array z = x;
        for (int layer = 1; layer <= 48; ++layer) {
            z = hc::fused_norm(z, weight);
            if (every > 0 && layer % every == 0) {
                pipeline.submit(z);
            }
        }
        pipeline.fence();
        return Arrays{z};
    };
    std::vector<Variant> variants;
    for (const auto& spec : specs) {
        const int every = int(spec.at(0));
        variants.push_back({[&, every] { return chain(every); }, [&] { return chain(0); }, nullptr, {0.0f, 0.0f}});
    }
    trial(out, variants, hot);
}

constexpr int row_n = 8192;
constexpr int row_k = 2560;

void run_row(Out& out, const Spec& group, const std::vector<Spec>& specs, int hot) {
    const int g = int(group.at(0)), b = int(group.at(1));
    const bool repacked = group.at(2) != 0;
    const auto w = repacked ? gguf({row_n, row_k}, g, b, 91) : packed({row_n, row_k}, g, b, mx::bfloat16, 91);
    const bool finite = mx::metal::is_nax_available() && vf::nax_verify_qmv::finite_affine(w[1], w[2], b);
    std::vector<Variant> variants;
    for (const auto& spec : specs) {
        const int route = int(spec.at(0)), m = int(spec.at(1));
        auto x = normal({m, row_k}, 92 + m);
        auto stock = [&, x] {
            return Arrays{mx::squeeze(mx::quantized_matmul(mx::expand_dims(x, 1), mx::expand_dims(w[0], 0),
                                                           mx::expand_dims(w[1], 0), mx::expand_dims(w[2], 0),
                                                           true, g, b), 1)};
        };
        switch (route) {
        case 0:
            variants.push_back({[&, x] {
                                    // The engine pairs the rows of four-row batches.
                                    auto y = vf::row_exact_qmv::project(x, w[0], w[1], w[2], g, b, true);
                                    if (!y) {
                                        throw Skip{"shape_unsupported", "row-exact QMV does not take this shape"};
                                    }
                                    return Arrays{*y};
                                },
                                stock, nullptr, {0.0f, 0.0f}});
            break;
        case 1:
            variants.push_back({stock, nullptr, nullptr, {}});
            break;
        case 2:
            variants.push_back({[&, x] {
                                    if (!mx::metal::is_nax_available()) {
                                        throw Skip{"requires_nax", "the GPU has no neural accelerators"};
                                    }
                                    // The engine checks the affine scales once per weight.
                                    auto y = vf::nax_verify_qmv::project(x, w[0], w[1], w[2], g, b, true, finite);
                                    if (!y) {
                                        throw Skip{"shape_unsupported", "NAX verify QMV does not take this shape"};
                                    }
                                    return Arrays{*y};
                                },
                                stock, nullptr, {1e-3f, 2e-2f}});
            break;
        default:
            throw std::invalid_argument("unknown row variant");
        }
    }
    trial(out, variants, hot);
}

constexpr int moe_experts = 24;
constexpr int moe_top = 10;

void run_moe(Out& out, const Spec& group, const std::vector<Spec>& specs, int hot) {
    const int g = int(group.at(0)), b = int(group.at(1));
    const bool repacked = group.at(2) != 0;
    auto make = [&](int n, int k, int seed) {
        auto p = repacked ? gguf({moe_experts, n, k}, g, b, seed) : packed({moe_experts, n, k}, g, b, mx::bfloat16, seed);
        return mo::Projection{p[0], p[1], p[2]};
    };
    const auto gate = make(640, 2560, 101), up = make(640, 2560, 102), down = make(2560, 640, 103);
    auto alias = [](const mo::Projection& p) {
        return mo::Projection{mo::binding(p.packed, true), mo::binding(p.scales, true), mo::binding(p.biases, true)};
    };
    mo::Plan plan{.gate = alias(gate), .up = alias(up), .down = alias(down)};
    plan.gu_group = g;
    plan.down_group = g;
    plan.gu_bits = b;
    plan.down_bits = b;
    plan.experts = moe_experts;
    plan.aliases = true;
    std::vector<Variant> variants;
    for (const auto& spec : specs) {
        const int route = int(spec.at(0)), m = int(spec.at(1));
        auto x = normal({m, 2560}, 104 + m);
        auto scores = mx::full({m, moe_top}, 0.1f, mx::bfloat16);
        std::vector<uint32_t> host(size_t(m) * moe_top);
        for (int i = 0; i < m * moe_top; ++i) {
            host[i] = uint32_t((i * 7 + 3) % moe_experts);
        }
        auto ids = Array(host.data(), {m, moe_top}, mx::uint32);
        mx::eval(ids, scores);
        auto stock = [&, x, ids, scores, m] {
            auto gather = [&](const mo::Projection& p, const Array& input) {
                return mx::gather_qmm(input, p.packed, p.scales, p.biases, std::nullopt, ids, true, g, b);
            };
            auto in = mx::reshape(x, {m, 1, 1, 2560});
            auto t = gather(gate, in);
            auto d = gather(down, t * mx::sigmoid(t) * gather(up, in));
            return Arrays{mx::sum(mx::reshape(d, {m, moe_top, 2560}) * mx::expand_dims(scores, -1), -2)};
        };
        if (route == 0) {
            variants.push_back({[&, x, ids, scores] {
                                    return Arrays{mo::combine(plan, mo::activate(plan, x, ids, false), ids, scores, false)};
                                },
                                stock, nullptr, {1e-3f, 3e-2f}});
        } else {
            variants.push_back({stock, nullptr, nullptr, {}});
        }
    }
    trial(out, variants, hot);
}

void run_prefill_moe(Out& out, const Spec& group, const std::vector<Spec>& specs, int hot) {
    const int g = int(group.at(0));
    namespace fp = vf::flash_prefill_moe;
    constexpr int experts = 512, hidden = fp::hidden, inner = fp::intermediate, top = 10;
    const auto gate = packed({experts, inner, hidden}, g, 4, mx::bfloat16, 111);
    const auto up = packed({experts, inner, hidden}, g, 4, mx::bfloat16, 112);
    const fp::Packed packed_gate{gate[0], gate[1], gate[2]}, packed_up{up[0], up[1], up[2]};
    // Qualify once before any timed call. The probe only runs on GPUs with NAX.
    const bool qualified = mx::metal::is_nax_available() && fp::qualified(hidden, inner, g);
    std::vector<Variant> variants;
    for (const auto& spec : specs) {
        const int route = int(spec.at(0)), m = int(spec.at(1));
        auto tokens = normal({m, hidden}, 113 + m);
        // Sorted routes with the token row of each route.
        std::vector<std::pair<uint32_t, uint32_t>> pairs;
        for (int i = 0; i < m * top; ++i) {
            pairs.emplace_back(uint32_t((i * 137) % experts), uint32_t(i / top));
        }
        std::sort(pairs.begin(), pairs.end());
        std::vector<uint32_t> route_ids, rows;
        for (auto [expert, row] : pairs) {
            route_ids.push_back(expert);
            rows.push_back(row);
        }
        auto ids = Array(route_ids.data(), {m * top}, mx::uint32);
        auto row_map = Array(rows.data(), {m * top}, mx::uint32);
        mx::eval(ids, row_map);
        auto stock = [&, tokens, ids, row_map, g] {
            return Arrays{fp::reference(tokens, packed_gate, packed_up, ids, row_map, {}, g)};
        };
        if (route == 0) {
            variants.push_back({[&, tokens, ids, row_map, g] {
                                    if (!mx::metal::is_nax_available()) {
                                        throw Skip{"requires_nax", "the GPU has no neural accelerators"};
                                    }
                                    if (!qualified) {
                                        throw Skip{"not_qualified", "the gate and up kernel did not pass its exactness probe"};
                                    }
                                    return Arrays{fp::mapped_gate_up(tokens, packed_gate, packed_up, ids, row_map, {}, g)};
                                },
                                stock, nullptr, {0.0f, 0.0f}});
        } else {
            variants.push_back({stock, nullptr, nullptr, {}});
        }
    }
    trial(out, variants, hot);
}

// Calibrated quantization of one batch of DeepSeek-V4.1 routed experts: gate and up as
// 2-bit and 3-bit candidates in one sweep, then the down projection at 3 bits in act order.
// Weights are MXFP4 like the official layer and each expert has a full-rank Hessian with
// correlated features. The first call checks that the packed weights dequantize to the
// values the sweep used and that GPTQ lowers the output error below 0.65 of round to
// nearest. Stage times are means over the timed rounds, and `layer_gptq_s` scales one
// batch to the 384 experts of a layer.
void run_gptq(Out& out, const Spec& group, const std::vector<Spec>&, int hot) {
    namespace gq = vf::dsv41_gptq;
    const int batch = int(group.at(0));
    constexpr int hidden = 5120, intermediate = 2304, layer_experts = 384, rank = 64;
    auto mxfp4 = [&](int rows, int cols, int seed) {
        auto codes = mx::random::bits({batch, rows, cols / 8}, 4, mx::random::key(seed));
        auto scales = mx::astype(mx::random::randint(118, 124, {batch, rows, cols / 32}, mx::int32,
                                                     mx::random::key(seed + 1)),
                                 mx::uint8);
        auto w = mx::dequantize(codes, scales, std::nullopt, 32, 4, "mxfp4", std::nullopt, mx::float32);
        mx::eval(w);
        return w;
    };
    auto gate_up = [&] {
        auto w1 = mxfp4(intermediate, hidden, 301);
        auto w3 = mxfp4(intermediate, hidden, 303);
        auto w = mx::concatenate({w1, w3, w1, w3}, 1);
        mx::eval(w);
        return w;
    }();
    auto down = mxfp4(hidden, intermediate, 305);
    // H = V V^T + diag(d), one expert at a time on the GPU.
    auto hessians = [&](int d, int seed) {
        std::vector<float> h(size_t(batch) * d * d);
        for (int e = 0; e < batch; ++e) {
            auto v = mx::random::normal({d, rank}, mx::float32, 0.0f, 1.0f, mx::random::key(seed + e));
            auto diag = mx::random::uniform(0.01f, 1.0f, {d}, mx::float32, mx::random::key(seed + 7919 + e));
            auto he = mx::matmul(v, mx::transpose(v)) + mx::diag(diag);
            mx::eval(he);
            std::memcpy(h.data() + size_t(e) * d * d, he.data<float>(), sizeof(float) * size_t(d) * d);
        }
        return h;
    };
    const auto h_in = hessians(hidden, 311);
    const auto h_mid = hessians(intermediate, 313);
    const std::vector<int64_t> samples(batch, 4096);
    const int split = 2 * intermediate;
    gq::Options gate_up_options{split, 2, 3, false, true, false};
    gq::Options down_options{0, 3, 3, true, true, false};

    gq::Timings hot_time;
    int rounds = 0;
    bool first = true;
    uint64_t peak = 0;
    std::vector<std::pair<std::string, double>> ratios;
    Variant variant;
    variant.run = [&] {
        if (!first) {
            gq::solve(gate_up, h_in, samples, gate_up_options, &hot_time);
            gq::solve(down, h_mid, samples, down_options, &hot_time);
            ++rounds;
            return Arrays{};
        }
        first = false;
        mx::reset_peak_memory();
        auto checked = [&](const mx::array& w, const std::vector<float>& h, gq::Options options, const char* name) {
            options.record = true;
            const auto gptq = gq::solve(w, h, samples, options);
            peak = std::max<uint64_t>(peak, mx::get_peak_memory());
            options.record = false;
            options.feedback = false;
            const auto rtn = gq::solve(w, h, samples, options);
            uint64_t mismatches = 0;
            for (size_t p = 0; p < gptq.parts.size(); ++p) {
                const auto& part = gptq.parts[p];
                auto rows = mx::slice(w, {0, part.first_row, 0}, {batch, part.first_row + part.rows, w.shape(2)});
                auto deq = gq::dequantize(part);
                auto used = mx::slice(gptq.recorded[0], {0, part.first_row, 0},
                                      {batch, part.first_row + part.rows, w.shape(2)});
                mismatches += differing(deq, mx::contiguous(used));
                double ours = 0, base = 0;
                for (double v : gq::output_error(rows, deq, h)) {
                    ours += v;
                }
                for (double v : gq::output_error(rows, gq::dequantize(rtn.parts[p]), h)) {
                    base += v;
                }
                const double ratio = ours / base;
                ratios.emplace_back(std::string("mse_ratio_") + name + "_" + std::to_string(part.bits) + "bit", ratio);
                if (!(ratio < 0.65)) {
                    throw std::runtime_error(std::string(name) + " GPTQ output error is " + std::to_string(ratio) +
                                             " of round to nearest, not below 0.65");
                }
            }
            return mismatches;
        };
        const uint64_t mismatches = checked(gate_up, h_in, gate_up_options, "w13") +
                                    checked(down, h_mid, down_options, "w2_act_order");
        return Arrays{Array(uint32_t(mismatches))};
    };
    variant.reference = [] { return Arrays{Array(uint32_t(0))}; };
    std::vector<Variant> variants{variant};
    trial(out, variants, hot);
    for (const auto& [name, value] : ratios) {
        out.line("metric", 0, name, value);
    }
    if (peak > 0) {
        out.line("metric", 0, "peak_metal_mib", double(peak) / (1 << 20));
    }
    if (rounds > 0) {
        const double total = hot_time.factor_ms + hot_time.panel_ms + hot_time.trail_ms + hot_time.pack_ms;
        out.line("metric", 0, "amx_chol_ms", hot_time.factor_ms / rounds);
        out.line("metric", 0, "panel_ms", hot_time.panel_ms / rounds);
        out.line("metric", 0, "trail_gemm_ms", hot_time.trail_ms / rounds);
        out.line("metric", 0, "pack_ms", hot_time.pack_ms / rounds);
        out.line("metric", 0, "layer_gptq_s", total / rounds / 1000.0 * layer_experts / batch);
    }
}

void run_nax41(Out& out, const Spec& group, const std::vector<Spec>& specs, int hot) {
    const bool has_nax = mx::metal::is_nax_available();
    const bool has_apple11 = vf::apple11_nax_available();
    if (!has_nax) {
        for (size_t i = 0; i < specs.size(); ++i) {
            out.line("skip", i, "requires_nax", "the GPU does not support Metal 4 NAX");
        }
        return;
    }

    bool any_runnable = false;
    bool need_i8 = false;
    bool need_u8 = false;
    bool need_fp8 = false;
    bool need_fp4 = false;
    for (const auto& spec : specs) {
        const auto dt = static_cast<vf::metal41::MatmulDtype>(int(spec.at(0)));
        const int lay_code = int(spec.at(1));
        const bool runnable = (lay_code == 2) ? has_nax : has_apple11;
        if (!runnable) {
            continue;
        }
        any_runnable = true;
        if (dt == vf::metal41::MatmulDtype::Int8) need_i8 = true;
        else if (dt == vf::metal41::MatmulDtype::Uint8) need_u8 = true;
        else if (dt == vf::metal41::MatmulDtype::Fp8) need_fp8 = true;
        else if (dt == vf::metal41::MatmulDtype::Fp4) need_fp4 = true;
    }
    if (!any_runnable) {
        for (size_t i = 0; i < specs.size(); ++i) {
            out.line("skip", i, "requires_nax", "the GPU does not support Apple11 Metal 4.1 NAX");
        }
        return;
    }

    const int n = int(group.at(0));
    constexpr int check_rows = 16;

    // Pre-check Uint8 support once on a 64x64x64 tile outside the timed window.
    bool uint8_qualified = true;
    std::string uint8_skip_detail;
    if (need_u8) {
        try {
            auto probe_a = mx::full({64, 64}, uint8_t(200), mx::uint8);
            auto probe_b = mx::full({64, 64}, uint8_t(1), mx::uint8);
            auto probe_out = vf::metal41::matmul(
                probe_a, probe_b,
                vf::metal41::MatmulConfig{vf::metal41::MatmulDtype::Uint8, vf::metal41::MatmulLayout::TgSram, 64, 4});
            mx::eval(probe_out);
            mx::synchronize();
        } catch (const std::exception& error) {
            uint8_qualified = false;
            uint8_skip_detail = error.what();
        }
    }

    // Synthetic int8 in [-15, 15] and uint8 in [0, 15] (with >= 128 values in the check
    // rows to verify unsigned arithmetic) stay inside float32's exact 24-bit integer range.
    std::optional<Array> i8_a, i8_b;
    if (need_i8) {
        i8_a = mx::astype(mx::random::randint(-15, 16, {n, n}, mx::int32, mx::random::key(411)), mx::int8);
        mx::eval(*i8_a);
        i8_b = mx::astype(mx::random::randint(-15, 16, {n, n}, mx::int32, mx::random::key(412)), mx::int8);
        mx::eval(*i8_b);
    }

    auto make_u8 = [&](int seed) {
        std::mt19937 rng(seed);
        std::vector<uint8_t> host(size_t(n) * n);
        for (auto& byte : host) {
            byte = uint8_t(rng() % 16);
        }
        // Inject >= 128 values into the first 64 columns of check_rows so signed vs unsigned
        // interpretation differs immediately while keeping dot products < 2^24.
        const int inject_rows = std::min(n, check_rows);
        const int inject_cols = std::min(n, 64);
        for (int r = 0; r < inject_rows; ++r) {
            for (int c = 0; c < inject_cols; ++c) {
                host[size_t(r) * n + c] = uint8_t(180 + (r + c) % 40);
            }
        }
        auto arr = Array(host.data(), {n, n}, mx::uint8);
        mx::eval(arr);
        return arr;
    };
    std::optional<Array> u8_a, u8_b;
    if (need_u8) {
        u8_a = make_u8(413);
        u8_b = make_u8(414);
    }

    // Representative finite OCP FP8 E4M3FN codes. Row 0 tests 0x7E (+448.0, would be
    // Inf/NaN in IEEE E4M3); row 1 isolates subnormal 0x01 (2^-9) against 1.0 in B row 0.
    std::optional<Array> fp8_a, fp8_b;
    if (need_fp8) {
        std::vector<uint8_t> fp8_lut;
        fp8_lut.reserve(96);
        for (uint8_t sign : {uint8_t(0x00), uint8_t(0x80)}) {
            for (uint8_t exp = 3; exp <= 8; ++exp) {
                for (uint8_t mant = 0; mant < 8; ++mant) {
                    fp8_lut.push_back(uint8_t(sign | (exp << 3) | mant));
                }
            }
        }
        auto make_fp8 = [&](int seed, bool is_a) {
            std::mt19937 rng(seed);
            std::vector<uint8_t> host(size_t(n) * n);
            for (auto& byte : host) {
                byte = fp8_lut[rng() % fp8_lut.size()];
            }
            if (n >= 16) {
                if (is_a) {
                    host[0] = 0x7E; // +448.0 in OCP E4M3FN
                    for (int c = 0; c < n; ++c) {
                        host[size_t(n) + c] = 0x01; // +2^-9 subnormal on dedicated row 1
                    }
                } else {
                    for (int c = 0; c < n; ++c) {
                        host[c] = 0x38; // +1.0 on row 0 so C[1, 0] = n * 2^-9
                    }
                }
            }
            auto arr = Array(host.data(), {n, n}, mx::uint8);
            mx::eval(arr);
            return arr;
        };
        fp8_a = make_fp8(415, true);
        fp8_b = make_fp8(416, false);
    }

    std::optional<Array> fp4_a, fp4_b;
    if (need_fp4) {
        auto make_fp4 = [&](int seed) {
            std::mt19937 rng(seed);
            std::vector<uint8_t> host(size_t(n) * (n / 2));
            for (auto& byte : host) {
                byte = uint8_t(rng() & 0xFFu);
            }
            auto arr = Array(host.data(), {n, n / 2}, mx::uint8);
            mx::eval(arr);
            return arr;
        };
        fp4_a = make_fp4(417);
        fp4_b = make_fp4(418);
    }

    auto decode_fp8_rows = [&](const Array& arr, int rows) {
        std::vector<float> f(size_t(rows) * n);
        const auto* raw = arr.data<uint8_t>();
        for (size_t i = 0; i < f.size(); ++i) {
            f[i] = vf::metal41::decode_fp8_e4m3fn(raw[i]);
        }
        auto out_arr = Array(f.data(), {rows, n}, mx::float32);
        mx::eval(out_arr);
        return out_arr;
    };
    auto decode_fp4_rows = [&](const Array& arr, int rows) {
        std::vector<float> f(size_t(rows) * n);
        const auto* raw = arr.data<uint8_t>();
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < n; c += 2) {
                const uint8_t packed = raw[size_t(r) * (n / 2) + (c / 2)];
                f[size_t(r) * n + c] = vf::metal41::decode_fp4_e2m1fn(packed & 0x0Fu);
                f[size_t(r) * n + c + 1] = vf::metal41::decode_fp4_e2m1fn((packed >> 4) & 0x0Fu);
            }
        }
        auto out_arr = Array(f.data(), {rows, n}, mx::float32);
        mx::eval(out_arr);
        return out_arr;
    };

    std::vector<Variant> variants;
    for (const auto& spec : specs) {
        const auto dt = static_cast<vf::metal41::MatmulDtype>(int(spec.at(0)));
        const int lay_code = int(spec.at(1));
        const int bk = int(spec.at(2));
        const int64_t packed = spec.at(3);
        const int num_sg = int(packed & 0xFF);
        const int swizzle_log = int((packed >> 8) & 0xFF);
        const int bm = int((packed >> 16) & 0xFF);
        const int bn = int((packed >> 24) & 0xFF);
        const bool is_m40 = (lay_code == 2);
        const auto lay = is_m40 ? vf::metal41::MatmulLayout::TensorInline
                                : static_cast<vf::metal41::MatmulLayout>(lay_code);
        const vf::metal41::MatmulConfig cfg{dt, lay, bk, num_sg, bm, bn, swizzle_log};

        auto run_fn = [&, cfg, dt, is_m40]() -> Arrays {
            if (!is_m40 && !has_apple11) {
                throw Skip{"requires_nax", "the GPU does not support Apple11 Metal 4.1 NAX"};
            }
            if (is_m40) {
                return Arrays{vf::metal41::matmul_m40_int8_inline(
                    *i8_a, *i8_b, vf::metal41::effective_bm(cfg), vf::metal41::effective_bn(cfg),
                    cfg.bk, cfg.swizzle_log)};
            }
            if (dt == vf::metal41::MatmulDtype::Uint8 && !uint8_qualified) {
                throw Skip{"not_qualified", uint8_skip_detail};
            }
            const auto& a = dt == vf::metal41::MatmulDtype::Int8    ? *i8_a
                            : dt == vf::metal41::MatmulDtype::Uint8 ? *u8_a
                            : dt == vf::metal41::MatmulDtype::Fp8   ? *fp8_a
                                                                    : *fp4_a;
            const auto& b = dt == vf::metal41::MatmulDtype::Int8    ? *i8_b
                            : dt == vf::metal41::MatmulDtype::Uint8 ? *u8_b
                            : dt == vf::metal41::MatmulDtype::Fp8   ? *fp8_b
                                                                    : *fp4_b;
            return Arrays{vf::metal41::matmul(a, b, cfg)};
        };

        auto ref_fn = [&, dt]() -> Arrays {
            if (dt == vf::metal41::MatmulDtype::Int8) {
                auto ref = mx::astype(
                    mx::matmul(mx::astype(*i8_a, mx::float32), mx::transpose(mx::astype(*i8_b, mx::float32))),
                    mx::int32);
                mx::eval(ref);
                return Arrays{std::move(ref)};
            }
            if (dt == vf::metal41::MatmulDtype::Uint8) {
                auto ref = mx::astype(
                    mx::matmul(mx::astype(*u8_a, mx::float32), mx::transpose(mx::astype(*u8_b, mx::float32))),
                    mx::int32);
                mx::eval(ref);
                return Arrays{std::move(ref)};
            }
            if (dt == vf::metal41::MatmulDtype::Fp8) {
                auto a_sub = decode_fp8_rows(*fp8_a, check_rows);
                auto b_f32 = decode_fp8_rows(*fp8_b, n);
                return Arrays{mx::matmul(a_sub, mx::transpose(b_f32))};
            }
            auto a_sub = decode_fp4_rows(*fp4_a, check_rows);
            auto b_f32 = decode_fp4_rows(*fp4_b, n);
            return Arrays{mx::matmul(a_sub, mx::transpose(b_f32))};
        };

        const bool is_int = (dt == vf::metal41::MatmulDtype::Int8 || dt == vf::metal41::MatmulDtype::Uint8);
        const Tolerance tol = is_int ? Tolerance{0.0f, 0.0f} : Tolerance{0.0f, 2e-3f};
        std::function<Arrays(const Arrays&)> view_fn;
        if (!is_int) {
            view_fn = [n](const Arrays& y) { return Arrays{mx::slice(y[0], {0, 0}, {check_rows, n})}; };
        }
        variants.push_back({std::move(run_fn), std::move(ref_fn), std::move(view_fn), tol});
    }
    trial(out, variants, hot);
}

using Runner = void (*)(Out&, const Spec&, const std::vector<Spec>&, int);

Runner runner(std::string_view kind) {
    static const std::pair<std::string_view, Runner> table[] = {
        {"mem", run_mem}, {"gemm", run_gemm}, {"nax41", run_nax41}, {"qmm", run_qmm}, {"gather", run_gather},
        {"sdpa", run_sdpa}, {"gdn", run_gdn}, {"sched", run_sched}, {"qsa_attention", run_qsa_attention},
        {"qsa_rows", run_qsa_rows}, {"hc", run_hc}, {"pipeline", run_pipeline}, {"row", run_row},
        {"moe", run_moe}, {"prefill_moe", run_prefill_moe}, {"gptq", run_gptq},
    };
    for (const auto& [name, run] : table) {
        if (name == kind) {
            return run;
        }
    }
    return nullptr;
}

std::string text_of(const std::variant<std::string, size_t>& value) {
    if (const auto* text = std::get_if<std::string>(&value)) {
        return *text;
    }
    return std::to_string(std::get<size_t>(value));
}

}  // namespace
}  // namespace vf::probe

// Writes `key value` lines that describe the GPU and the MLX build.
extern "C" int vf_probe_device(void (*emit)(void*, const char*), void* context) noexcept {
    using namespace vf::probe;
    Out out(emit, context);
    try {
        out.line("mlx_version", mx::version());
        if (!mx::metal::is_available()) {
            out.line("metal", 0);
            return 0;
        }
        out.line("metal", 1);
        out.line("nax", mx::metal::is_nax_available() ? 1 : 0);
        out.line("apple11_nax", vf::apple11_nax_available() ? 1 : 0);
        for (const auto& [key, value] : mx::device_info(mx::Device::gpu)) {
            out.line("info." + key, one_line(text_of(value)));
        }
        auto* device = mx::metal::device(mx::Device::gpu).mtl_device();
        out.line("gpu_name", one_line(device->name()->utf8String()));
        out.line("recommended_working_set_bytes", device->recommendedMaxWorkingSetSize());
        out.line("max_buffer_bytes", device->maxBufferLength());
        return 0;
    } catch (const std::exception& error) {
        out.line("error", one_line(error.what()));
        return 1;
    } catch (...) {
        out.line("error", "unknown exception");
        return 1;
    }
}

// Runs one group. `group` holds the group parameters and `variants` holds `count`
// variant specs of `stride` integers each. Results go to `emit` as text lines.
extern "C" int vf_probe_run(const char* kind, const int64_t* group, size_t group_len, const int64_t* variants,
                            size_t count, size_t stride, int hot, uint64_t memory_limit_bytes,
                            void (*emit)(void*, const char*), void* context) noexcept {
    using namespace vf::probe;
    Out out(emit, context);
    try {
        const auto run = runner(kind);
        if (!run) {
            out.line("error", "unknown probe kind", kind);
            return 2;
        }
        vf::set_default_device(mx::Device::gpu);
        if (memory_limit_bytes > 0) {
            mx::set_memory_limit(memory_limit_bytes);
        }
        Spec spec(group, group + group_len);
        std::vector<Spec> specs;
        for (size_t i = 0; i < count; ++i) {
            specs.emplace_back(variants + i * stride, variants + (i + 1) * stride);
        }
        mx::reset_peak_memory();
        run(out, spec, specs, hot);
        mx::synchronize();
        out.line("mlx_peak_bytes", mx::get_peak_memory());
        return 0;
    } catch (const std::exception& error) {
        out.line("error", one_line(error.what()));
        return 1;
    } catch (...) {
        out.line("error", "unknown exception");
        return 1;
    }
}
