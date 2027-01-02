#include "stream_sync.hpp"
#include "deepseek41.hpp"
#include "dsv41_indexer_cohort.hpp"
#include "sampling_readout.hpp"
#include "text_readout.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iomanip>
#include <locale>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <unordered_set>

namespace vf::dsv41 {

thread_local uint64_t cohort_tail_readout_batch_calls = 0;

namespace {

std::mutex& profile_mutex() {
    static std::mutex mutex;
    return mutex;
}

uint16_t f32_to_bf16_rne(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        if ((bits & 0x007fffffu) != 0) {
            return static_cast<uint16_t>((bits >> 16) | 0x0040u);
        }
        return static_cast<uint16_t>(bits >> 16);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

std::array<uint8_t, 32> sha256_bytes(std::span<const uint8_t> data) {
    static constexpr std::array<uint32_t, 64> k{{
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    }};
    auto rotr = [](uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); };
    std::array<uint32_t, 8> h{{
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    }};
    auto compress = [&](const uint8_t block[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
                   (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + s1 + ch + k[static_cast<size_t>(i)] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    size_t offset = 0;
    while (data.size() - offset >= 64) {
        compress(data.data() + offset);
        offset += 64;
    }
    uint8_t tail[128]{};
    const size_t rem = data.size() - offset;
    if (rem > 0) {
        std::memcpy(tail, data.data() + offset, rem);
    }
    tail[rem] = 0x80u;
    const size_t total_blocks = (rem + 1 + 8 <= 64) ? 1 : 2;
    const uint64_t bit_len = static_cast<uint64_t>(data.size()) * 8ULL;
    for (int i = 0; i < 8; ++i) {
        tail[total_blocks * 64 - 8 + static_cast<size_t>(i)] =
            static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xffu);
    }
    compress(tail);
    if (total_blocks == 2) {
        compress(tail + 64);
    }

    std::array<uint8_t, 32> out{};
    for (size_t i = 0; i < 8; ++i) {
        out[4 * i] = static_cast<uint8_t>((h[i] >> 24) & 0xffu);
        out[4 * i + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xffu);
        out[4 * i + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xffu);
        out[4 * i + 3] = static_cast<uint8_t>(h[i] & 0xffu);
    }
    return out;
}

}  // namespace

std::optional<std::array<uint8_t, 32>> compute_gate_bias_bf16_sha256(
    const Weights& weights, const std::string& prefix, int num_layers, int moe_experts) {
    if (num_layers <= 0 || moe_experts <= 0) {
        return std::nullopt;
    }
    std::vector<uint8_t> bytes;
    bytes.reserve(static_cast<size_t>(num_layers) * static_cast<size_t>(moe_experts) * 2u);
    const std::string base = prefix.empty() ? std::string() : (prefix + ".");
    for (int l = 0; l < num_layers; ++l) {
        const std::string key = base + "layers." + std::to_string(l) + ".ffn.gate.bias";
        if (!weights.has(key)) {
            return std::nullopt;
        }
        const auto& tensor = weights.get(key);
        if (tensor.ndim() != 1 || tensor.shape(0) != moe_experts) {
            return std::nullopt;
        }
        if (tensor.dtype() == mx::bfloat16) {
            Array c = (tensor.is_available() && !tensor.has_primitive() && tensor.flags().row_contiguous)
                          ? tensor
                          : mx::contiguous(tensor);
            if (!c.is_available() || c.has_primitive()) {
                mx::eval(c);
            }
            const auto* ptr = c.data<uint16_t>();
            for (int e = 0; e < moe_experts; ++e) {
                const uint16_t bits = ptr[e];
                bytes.push_back(static_cast<uint8_t>(bits & 0xffu));
                bytes.push_back(static_cast<uint8_t>((bits >> 8) & 0xffu));
            }
        } else {
            Array c = tensor.dtype() == mx::float32 ? mx::contiguous(tensor)
                                                    : mx::contiguous(mx::astype(tensor, mx::float32));
            if (!c.is_available() || c.has_primitive()) {
                mx::eval(c);
            }
            const auto* ptr = c.data<float>();
            for (int e = 0; e < moe_experts; ++e) {
                const uint16_t bits = f32_to_bf16_rne(ptr[e]);
                bytes.push_back(static_cast<uint8_t>(bits & 0xffu));
                bytes.push_back(static_cast<uint8_t>((bits >> 8) & 0xffu));
            }
        }
    }
    return sha256_bytes(bytes);
}

void ProfileTotals::merge(const ProfileTotals& other) {
    for (size_t i = 0; i < ms.size(); ++i) ms[i] += other.ms[i];
    wall_ms += other.wall_ms;
    encoder_ms += other.encoder_ms;
    decoder_ms += other.decoder_ms;
    prompt_tokens += other.prompt_tokens;
    chunk_count += other.chunk_count;
    cone_replay_rows += other.cone_replay_rows;
    cone_replay_layer_rows += other.cone_replay_layer_rows;
    steps += other.steps;
    total_verify_rows += other.total_verify_rows;
    committed_tokens += other.committed_tokens;
    accepted_tokens += other.accepted_tokens;
    draft_tokens += other.draft_tokens;
    unique_experts += other.unique_experts;
    routed_layers += other.routed_layers;
    max_width = std::max(max_width, other.max_width);
}

std::string ProfileTotals::json(bool prefill, int prefill_chunk_rows, bool dspark_loaded) const {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::fixed << std::setprecision(6) << std::boolalpha
        << "{\"profile_mode\":\"sync_phases\",\"phase\":\""
        << (prefill ? "prefill" : "generation") << "\",\"max_width\":" << max_width
        << ",\"wall_ms\":" << wall_ms;
    if (prefill) {
        out << ",\"prompt_tokens\":" << prompt_tokens
            << ",\"chunk_count\":" << chunk_count
            << ",\"prefill_chunk_rows\":" << prefill_chunk_rows
            << ",\"cone_replay_rows\":" << cone_replay_rows
            << ",\"cone_replay_layer_rows\":" << cone_replay_layer_rows
            << ",\"encoder_ms\":" << encoder_ms
            << ",\"decoder_ms\":" << decoder_ms;
    } else {
        const auto average = [](uint64_t sum, uint64_t count) {
            return count ? static_cast<double>(sum) / static_cast<double>(count) : 0.0;
        };
        out << ",\"steps\":" << steps
            << ",\"total_verify_rows\":" << total_verify_rows
            << ",\"committed_tokens\":" << committed_tokens
            << ",\"accepted_tokens\":" << accepted_tokens
            << ",\"draft_tokens\":" << draft_tokens
            << ",\"dspark_loaded\":" << dspark_loaded
            << ",\"avg_verify_rows\":" << average(total_verify_rows, steps)
            << ",\"avg_committed_tokens\":" << average(committed_tokens, steps)
            << ",\"avg_accepted_tokens\":" << average(accepted_tokens, steps)
            << ",\"avg_draft_tokens\":" << average(draft_tokens, steps)
            << ",\"avg_unique_experts_per_layer\":" << average(unique_experts, routed_layers);
    }

    const auto timings = [&](double divisor) {
        double attributed = 0;
        for (size_t i = 0; i < ms.size(); ++i) {
            const auto phase = static_cast<ProfilePhase>(i);
            if (prefill && (phase == ProfilePhase::moe_w2 || phase == ProfilePhase::dspark_draft ||
                            phase == ProfilePhase::lm_head || phase == ProfilePhase::sync_eval)) {
                continue;
            }
            auto name = profile_phase_names[i];
            double duration = ms[i];
            if (prefill && phase == ProfilePhase::moe_w13) {
                name = "moe_routed";
                duration += ms[static_cast<size_t>(ProfilePhase::moe_w2)];
            }
            out << ",\"" << name << "_ms\":" << duration / divisor;
            attributed += duration;
        }
        out << ",\"other_ms\":" << std::max(0.0, wall_ms - attributed) / divisor;
    };
    timings(1.0);
    if (!prefill) {
        const double divisor = static_cast<double>(std::max<uint64_t>(1, steps));
        out << ",\"avg_ms_per_step\":{\"wall_ms\":" << wall_ms / divisor;
        timings(divisor);
        out << '}';
    }
    out << '}';
    return out.str();
}

ProfileRun::~ProfileRun() {
    if (parent_ || (prefill_ ? totals_.chunk_count == 0 : totals_.steps == 0)) return;
    try {
        const auto line = totals_.json(prefill_, prefill_chunk_rows_, dspark_loaded_);
        std::fprintf(stderr, "[dsv41-profile] %s\n", line.c_str());
    } catch (...) {
        // Reporting must leave session teardown safe.
    }
}

std::shared_ptr<ProfileRun> ProfileRun::root(std::shared_ptr<ProfileRun> run) {
    while (run->parent_) run = run->parent_;
    return run;
}

void ProfileRun::join(std::shared_ptr<ProfileRun>& run, std::shared_ptr<ProfileRun>& lane) {
    std::lock_guard lock(profile_mutex());
    if (run) run = root(run);
    if (lane) lane = root(lane);
    if (!run) {
        run = lane;
    } else if (!lane) {
        lane = run;
    } else if (run != lane) {
        run->totals_.merge(lane->totals_);
        lane->parent_ = run;
        lane = run;
    }
}

void ProfileRun::add(const ProfileTotals& totals) {
    std::lock_guard lock(profile_mutex());
    auto* run = this;
    while (run->parent_) run = run->parent_.get();
    run->totals_.merge(totals);
}

ProfileScope::ProfileScope(std::shared_ptr<ProfileRun> run, bool prefill, bool instrument)
    : run_(std::move(run)), previous_(std::exchange(active_profile, instrument ? this : nullptr)),
      prefill_(prefill) {}

ProfileScope::~ProfileScope() {
    totals.wall_ms += std::chrono::duration<double, std::milli>(ProfileClock::now() - start_).count();
    active_profile = previous_;
    run_->add(totals);
}

void ProfileScope::routed_experts(const Array& ids, int experts) {
    if (prefill_) return;
    auto contiguous = mx::contiguous(ids);
    mx::eval(contiguous);
    seen_experts_.resize((static_cast<size_t>(experts) + 63) / 64);
    totals.unique_experts += count_unique_experts(
        {contiguous.data<uint32_t>(), contiguous.size()}, seen_experts_);
    ++totals.routed_layers;
}

bool Model::refresh_bos_sink_guard() {
    return refresh_bos_sink_guard_with_spec(kBosSinkGateBiasSha256, 40, 384, kBosSinkExperts);
}

bool Model::refresh_bos_sink_guard_with_spec(const std::array<uint8_t, 32>& expected_sha256,
                                             int required_layers,
                                             int required_experts,
                                             std::span<const BosSinkExpertEntry> entries) {
    has_bos_sink_guard = false;
    bos_sink_bias.assign(static_cast<size_t>(std::max(0, config.num_layers)), std::nullopt);
    if (config.num_layers != required_layers || config.moe_experts != required_experts ||
        config.bos_token_id != 0 || entries.empty()) {
        return false;
    }
    const auto digest = compute_gate_bias_bf16_sha256(weights, prefix, required_layers, required_experts);
    if (!digest || *digest != expected_sha256) {
        return false;
    }
    enable_bos_sink_guard_for_test(entries);
    return true;
}

void Model::enable_bos_sink_guard_for_test(std::span<const BosSinkExpertEntry> entries) {
    has_bos_sink_guard = false;
    bos_sink_bias.assign(static_cast<size_t>(std::max(0, config.num_layers)), std::nullopt);
    std::map<int, std::vector<int>> by_layer;
    for (const auto& entry : entries) {
        if (entry.layer < 0 || entry.layer >= config.num_layers ||
            entry.expert < 0 || entry.expert >= config.moe_experts) {
            throw std::out_of_range("DeepSeek BOS sink guard entry out of model bounds");
        }
        by_layer[entry.layer].push_back(entry.expert);
    }
    if (by_layer.empty()) {
        return;
    }
    std::vector<Array> to_eval;
    to_eval.reserve(by_layer.size());
    for (const auto& [layer, experts] : by_layer) {
        const std::string key = layer_key(layer) + ".ffn.gate.bias";
        const auto& src = weights.get(key);
        Array f32 = src.dtype() == mx::float32 ? mx::contiguous(src) : mx::contiguous(mx::astype(src, mx::float32));
        if (!f32.is_available() || f32.has_primitive()) {
            mx::eval(f32);
        }
        std::vector<float> vals(static_cast<size_t>(config.moe_experts));
        std::memcpy(vals.data(), f32.data<float>(), vals.size() * sizeof(float));
        for (int e : experts) {
            vals[static_cast<size_t>(e)] -= kBosSinkBiasPenalty;
        }
        Array penalized(vals.data(), {config.moe_experts}, mx::float32);
        to_eval.push_back(penalized);
        bos_sink_bias[static_cast<size_t>(layer)] = std::move(penalized);
    }
    mx::eval(to_eval);
    has_bos_sink_guard = true;
}

uint64_t Model::weight_bytes() const {
    std::unordered_set<uintptr_t> seen_ids;
    std::unordered_set<const void*> seen_buffers;
    uint64_t total = weights.packed_head ? weights.packed_head->nbytes() : 0;
    for (const auto& [name, arr] : weights.tensors) {
        (void)name;
        if (!seen_ids.insert(arr.id()).second) {
            continue;
        }
        if (arr.is_available() && !arr.has_primitive()) {
            const void* raw = arr.buffer().raw_ptr();
            if (raw != nullptr && !seen_buffers.insert(raw).second) {
                continue;
            }
        }
        total += static_cast<uint64_t>(arr.nbytes());
    }
    return total;
}

inline bool prefill_int8_enabled(vf::precision::Plan plan) {
    return (plan & vf::precision::k_ds41_prefill_int8) != 0;
}

// A pending cohort owns the decoder state needed by its original grids. A lane
// can be cancelled or reset before its peers flush, so it holds no Session pointers.
struct ConeCohort {
    struct Lane {
        Session decoder;
        ConeMidpointBuffer midpoint;
    };
    struct LaneChunk {
        int start;
        int end;
        bool has_row_kinds;
        bool all_non_bos;
    };

    ConeCohort(uint64_t id, size_t width, bool nax_sparse_prefill, bool shard_prefill,
               bool prefill_int8 = false)
        : id(id), nax_sparse_prefill(nax_sparse_prefill),
          shard_prefill(shard_prefill), prefill_int8(prefill_int8), lanes(width) {}

    // Nonzero and unique in the process, so a caller can tell a new cohort from a flushed one.
    uint64_t id;
    const bool nax_sparse_prefill;
    const bool shard_prefill;
    const bool prefill_int8;
    std::vector<Lane> lanes;
    std::deque<std::vector<LaneChunk>> chunks;
};

struct PrefillTrunk {
    // The arguments of the call. The session in caller slot i holds the pause ID `id + i`.
    uint64_t id = 0;
    std::vector<PrefillSegment> segments;
    vf::precision::Plan plan = vf::precision::exact;
    bool use_cone = false;
    // The routing guard of each session. It must not change between the layers of a chunk.
    std::vector<bool> bos_sink_guards;

    std::vector<size_t> caller_by_lane;
    bool cone_enabled = false;
    bool shard_prefill = false;
    int next_layer = 0;
    Array h{0.0f};
    Array pre_mix{0.0f};
    std::vector<LaneSharedAttn> shared_attns;
    std::vector<Array> taps;
};

int PrefillPause::next_layer() const { return trunk ? trunk->next_layer : 0; }

size_t PrefillPause::next_engram_table(const Config& config) const {
    return static_cast<size_t>(std::count_if(config.engram_layers.begin(), config.engram_layers.end(),
                                             [this](int layer) { return layer < next_layer(); }));
}

thread_local uint64_t cone_gather_midpoint_lanes_calls = 0;
thread_local uint64_t cone_compact_spans_calls = 0;

// Set VESPERFORGE_DSV41_FUSED_CONE_GATHER=0 to disable fused DS_CONE midpoint wraparound gather
// and h/pre_mix single-kernel compaction.
bool cone_gather_enabled() {
    const char* flag = std::getenv("VESPERFORGE_DSV41_FUSED_CONE_GATHER");
    return !(flag && flag[0] == '0' && flag[1] == '\0');
}

// Gather 1..4 DS_CONE midpoint ring ranges directly into contiguous (h, pre_mix) without
// per-lane wraparound concatenations or multi-lane concatenate allocations.
std::pair<Array, Array> cone_gather_midpoint_lanes_gpu(
    const std::vector<const Array*>& h_rings,
    const std::vector<const Array*>& pre_rings,
    const std::vector<int>& s0s,
    const std::vector<int>& lens,
    const std::vector<int>& caps,
    int hc_mult,
    int hidden_size) {
    const size_t width = h_rings.size();
    bool can_fuse = width >= 1 && width <= 4 &&
                    pre_rings.size() == width && s0s.size() == width &&
                    lens.size() == width && caps.size() == width &&
                    hc_mult > 0 && hidden_size > 0 &&
                    mx::default_device() == mx::Device::gpu && mx::metal::is_available() &&
                    cone_gather_enabled();
    int64_t total_rows_i64 = 0;
    const int64_t row_elems_i64 = static_cast<int64_t>(hc_mult) * static_cast<int64_t>(hidden_size);
    if (row_elems_i64 <= 0 || row_elems_i64 > std::numeric_limits<int>::max()) {
        can_fuse = false;
    }
    if (can_fuse) {
        for (size_t i = 0; i < width; ++i) {
            const Array* hr = h_rings[i];
            const Array* pr = pre_rings[i];
            if (!hr || !pr || caps[i] <= 0 || s0s[i] < 0 || s0s[i] >= caps[i] ||
                lens[i] < 0 || lens[i] > caps[i] ||
                hr->ndim() != 3 || hr->shape(0) != caps[i] ||
                hr->shape(1) != hc_mult || hr->shape(2) != hidden_size ||
                hr->dtype() != mx::bfloat16 || !is_known_row_contiguous(*hr) ||
                hr->size() < 8 ||
                pr->ndim() != 2 || pr->shape(0) != caps[i] || pr->shape(1) != hc_mult ||
                pr->dtype() != mx::float32 || !is_known_row_contiguous(*pr) ||
                pr->size() < 8) {
                can_fuse = false;
                break;
            }
            total_rows_i64 += lens[i];
        }
    }
    if (total_rows_i64 <= 0 || total_rows_i64 > std::numeric_limits<int>::max()) {
        can_fuse = false;
    }
    // Single non-wrapping lane is already a zero-copy slice; keep it free of copies.
    if (width == 1 && s0s[0] + lens[0] <= caps[0]) {
        return {mx::slice(*h_rings[0], {s0s[0], 0, 0}, {s0s[0] + lens[0], hc_mult, hidden_size}),
                mx::slice(*pre_rings[0], {s0s[0], 0}, {s0s[0] + lens[0], hc_mult})};
    }

    if (can_fuse) {
        ++cone_gather_midpoint_lanes_calls;
        const int total_rows = static_cast<int>(total_rows_i64);
        const int row_elems = static_cast<int>(row_elems_i64);
        int32_t mvals[20] = {};
        mvals[0] = total_rows;
        mvals[1] = static_cast<int32_t>(width);
        mvals[2] = row_elems;
        mvals[3] = hc_mult;
        int cur = 0;
        for (size_t i = 0; i < 4; ++i) {
            if (i < width) {
                mvals[16 + i] = cur;
                cur += lens[i];
                mvals[4 + i] = cur;
                mvals[8 + i] = s0s[i];
                mvals[12 + i] = caps[i];
            } else {
                mvals[16 + i] = total_rows;
                mvals[4 + i] = total_rows;
                mvals[8 + i] = 0;
                mvals[12 + i] = 1;
            }
        }
        static const auto kernel = vf::metal_kernel(
            "vf_dsv41_cone_gather_midpoint_lanes",
            {"h0", "h1", "h2", "h3", "p0", "p1", "p2", "p3", "meta"},
            {"h_out", "pre_out"},
            R"metal(
            const uint tid = thread_position_in_threadgroup.x;
            const uint out_row = threadgroup_position_in_grid.y;
            const uint total_rows = uint(meta[0]);
            if (out_row >= total_rows) return;

            uint lane = 0u;
            if (out_row >= uint(meta[4])) lane = 1u;
            if (lane == 1u && out_row >= uint(meta[5])) lane = 2u;
            if (lane == 2u && out_row >= uint(meta[6])) lane = 3u;

            const uint local_row = out_row - uint(meta[16u + lane]);
            const uint cap = uint(meta[12u + lane]);
            uint src_row = uint(meta[8u + lane]) + local_row;
            if (src_row >= cap) src_row -= cap;

            const device bfloat* h_src = (lane == 0u) ? h0 : ((lane == 1u) ? h1 : ((lane == 2u) ? h2 : h3));
            const device uint* p_src = (const device uint*)(
                (lane == 0u) ? p0 : ((lane == 1u) ? p1 : ((lane == 2u) ? p2 : p3)));

            const uint row_elems = uint(meta[2]);
            const uint hc = uint(meta[3]);
            const size_t dst_h_base = size_t(out_row) * size_t(row_elems);
            const size_t src_h_base = size_t(src_row) * size_t(row_elems);
            const device bfloat* src_ptr = h_src + src_h_base;
            device bfloat* dst_ptr = h_out + dst_h_base;
            if (((row_elems & 7u) == 0u) &&
                ((((ulong)(src_ptr) | (ulong)(dst_ptr)) & 15ul) == 0ul)) {
                const uint vec8 = row_elems >> 3;
                const device uint4* src8 = (const device uint4*)src_ptr;
                device uint4* dst8 = (device uint4*)dst_ptr;
                for (uint i = tid; i < vec8; i += 256u) {
                    dst8[i] = src8[i];
                }
            } else {
                const uint vec4 = row_elems >> 2;
                const device packed_ushort4* src4 = (const device packed_ushort4*)src_ptr;
                device packed_ushort4* dst4 = (device packed_ushort4*)dst_ptr;
                for (uint i = tid; i < vec4; i += 256u) {
                    dst4[i] = src4[i];
                }
                const uint tail_start = vec4 << 2;
                if (tail_start + tid < row_elems) {
                    ((device ushort*)dst_ptr)[tail_start + tid] =
                        ((const device ushort*)src_ptr)[tail_start + tid];
                }
            }
            for (uint i = tid; i < hc; i += 256u) {
                ((device uint*)pre_out)[size_t(out_row) * size_t(hc) + size_t(i)] =
                    p_src[size_t(src_row) * size_t(hc) + size_t(i)];
            }
            )metal",
            "",
            true);
        const Array& h0 = *h_rings[0];
        const Array& h1 = *(width > 1 ? h_rings[1] : h_rings[0]);
        const Array& h2 = *(width > 2 ? h_rings[2] : h_rings[0]);
        const Array& h3 = *(width > 3 ? h_rings[3] : h_rings[0]);
        const Array& p0 = *pre_rings[0];
        const Array& p1 = *(width > 1 ? pre_rings[1] : pre_rings[0]);
        const Array& p2 = *(width > 2 ? pre_rings[2] : pre_rings[0]);
        const Array& p3 = *(width > 3 ? pre_rings[3] : pre_rings[0]);
        auto outs = kernel(
            {h0, h1, h2, h3, p0, p1, p2, p3, Array(mvals, {20}, mx::int32)},
            {{total_rows, hc_mult, hidden_size}, {total_rows, hc_mult}},
            {mx::bfloat16, mx::float32},
            {256, total_rows, 1},
            {256, 1, 1},
            {},
            std::nullopt,
            false,
            {});
        return {std::move(outs[0]), std::move(outs[1])};
    }

    std::vector<Array> h_parts;
    std::vector<Array> pre_parts;
    h_parts.reserve(width);
    pre_parts.reserve(width);
    for (size_t i = 0; i < width; ++i) {
        const int s0 = s0s[i];
        const int len = lens[i];
        const int cap = caps[i];
        if (s0 + len <= cap) {
            h_parts.push_back(mx::slice(*h_rings[i], {s0, 0, 0}, {s0 + len, hc_mult, hidden_size}));
            pre_parts.push_back(mx::slice(*pre_rings[i], {s0, 0}, {s0 + len, hc_mult}));
        } else {
            const int second = len - (cap - s0);
            h_parts.push_back(mx::concatenate(
                {mx::slice(*h_rings[i], {s0, 0, 0}, {cap, hc_mult, hidden_size}),
                 mx::slice(*h_rings[i], {0, 0, 0}, {second, hc_mult, hidden_size})}, 0));
            pre_parts.push_back(mx::concatenate(
                {mx::slice(*pre_rings[i], {s0, 0}, {cap, hc_mult}),
                 mx::slice(*pre_rings[i], {0, 0}, {second, hc_mult})}, 0));
        }
    }
    Array h = width == 1 ? std::move(h_parts.front()) : mx::concatenate(h_parts, 0);
    Array pre = width == 1 ? std::move(pre_parts.front()) : mx::concatenate(pre_parts, 0);
    return {std::move(h), std::move(pre)};
}

// Compact multiple row spans of (h, pre_mix) in a single Metal dispatch (halving concat launches).
std::pair<Array, Array> cone_compact_spans_gpu(
    const Array& h_in,
    const Array& pre_in,
    const std::vector<int>& src_starts,
    const std::vector<int>& lens) {
    const size_t width = src_starts.size();
    const int hc_mult = (h_in.ndim() == 3) ? h_in.shape(1) : 0;
    const int hidden_size = (h_in.ndim() == 3) ? h_in.shape(2) : 0;
    if (width == 1) {
        return {mx::slice(h_in, {src_starts[0], 0, 0}, {src_starts[0] + lens[0], hc_mult, hidden_size}),
                mx::slice(pre_in, {src_starts[0], 0}, {src_starts[0] + lens[0], hc_mult})};
    }

    const int64_t row_elems_i64 = static_cast<int64_t>(hc_mult) * static_cast<int64_t>(hidden_size);
    bool can_fuse = width >= 2 && width <= 8 && lens.size() == width &&
                    h_in.ndim() == 3 && pre_in.ndim() == 2 &&
                    h_in.shape(0) == pre_in.shape(0) && h_in.shape(1) == pre_in.shape(1) &&
                    hc_mult > 0 && hidden_size > 0 &&
                    row_elems_i64 <= std::numeric_limits<int>::max() &&
                    h_in.dtype() == mx::bfloat16 && pre_in.dtype() == mx::float32 &&
                    is_known_row_contiguous(h_in) && is_known_row_contiguous(pre_in) &&
                    h_in.size() >= 8 && pre_in.size() >= 8 &&
                    mx::default_device() == mx::Device::gpu && mx::metal::is_available() &&
                    cone_gather_enabled();
    int64_t total_out_i64 = 0;
    if (can_fuse) {
        const int in_rows = h_in.shape(0);
        for (size_t i = 0; i < width; ++i) {
            if (src_starts[i] < 0 || lens[i] < 0 || src_starts[i] + lens[i] > in_rows) {
                can_fuse = false;
                break;
            }
            total_out_i64 += lens[i];
        }
    }
    if (total_out_i64 <= 0 || total_out_i64 > std::numeric_limits<int>::max()) {
        can_fuse = false;
    }

    if (can_fuse) {
        ++cone_compact_spans_calls;
        const int total_out = static_cast<int>(total_out_i64);
        const int row_elems = static_cast<int>(row_elems_i64);
        int32_t mvals[28] = {};
        mvals[0] = total_out;
        mvals[1] = static_cast<int32_t>(width);
        mvals[2] = row_elems;
        mvals[3] = hc_mult;
        int cur = 0;
        for (size_t i = 0; i < 8; ++i) {
            if (i < width) {
                mvals[12 + i] = cur;
                cur += lens[i];
                mvals[4 + i] = cur;
                mvals[20 + i] = src_starts[i];
            } else {
                mvals[12 + i] = total_out;
                mvals[4 + i] = total_out;
                mvals[20 + i] = 0;
            }
        }
        static const auto kernel = vf::metal_kernel(
            "vf_dsv41_cone_compact_spans",
            {"h_in", "pre_in", "meta"},
            {"h_out", "pre_out"},
            R"metal(
            const uint tid = thread_position_in_threadgroup.x;
            const uint out_row = threadgroup_position_in_grid.y;
            const uint total_out = uint(meta[0]);
            if (out_row >= total_out) return;

            const uint width = uint(meta[1]);
            uint lane = 0u;
            while (lane + 1u < width && out_row >= uint(meta[4u + lane])) {
                ++lane;
            }
            const uint src_row = uint(meta[20u + lane]) + (out_row - uint(meta[12u + lane]));
            const uint row_elems = uint(meta[2]);
            const uint hc = uint(meta[3]);
            const size_t dst_h_base = size_t(out_row) * size_t(row_elems);
            const size_t src_h_base = size_t(src_row) * size_t(row_elems);
            const device bfloat* src_ptr = h_in + src_h_base;
            device bfloat* dst_ptr = h_out + dst_h_base;
            if (((row_elems & 7u) == 0u) &&
                ((((ulong)(src_ptr) | (ulong)(dst_ptr)) & 15ul) == 0ul)) {
                const uint vec8 = row_elems >> 3;
                const device uint4* src8 = (const device uint4*)src_ptr;
                device uint4* dst8 = (device uint4*)dst_ptr;
                for (uint i = tid; i < vec8; i += 256u) {
                    dst8[i] = src8[i];
                }
            } else {
                const uint vec4 = row_elems >> 2;
                const device packed_ushort4* src4 = (const device packed_ushort4*)src_ptr;
                device packed_ushort4* dst4 = (device packed_ushort4*)dst_ptr;
                for (uint i = tid; i < vec4; i += 256u) {
                    dst4[i] = src4[i];
                }
                const uint tail_start = vec4 << 2;
                if (tail_start + tid < row_elems) {
                    ((device ushort*)dst_ptr)[tail_start + tid] =
                        ((const device ushort*)src_ptr)[tail_start + tid];
                }
            }
            for (uint i = tid; i < hc; i += 256u) {
                ((device uint*)pre_out)[size_t(out_row) * size_t(hc) + size_t(i)] =
                    ((const device uint*)pre_in)[size_t(src_row) * size_t(hc) + size_t(i)];
            }
            )metal",
            "",
            true);
        auto outs = kernel(
            {h_in, pre_in, Array(mvals, {28}, mx::int32)},
            {{total_out, hc_mult, hidden_size}, {total_out, hc_mult}},
            {mx::bfloat16, mx::float32},
            {256, total_out, 1},
            {256, 1, 1},
            {},
            std::nullopt,
            false,
            {});
        return {std::move(outs[0]), std::move(outs[1])};
    }

    std::vector<Array> h_parts;
    std::vector<Array> pre_parts;
    h_parts.reserve(width);
    pre_parts.reserve(width);
    for (size_t i = 0; i < width; ++i) {
        h_parts.push_back(mx::slice(h_in, {src_starts[i], 0, 0}, {src_starts[i] + lens[i], hc_mult, hidden_size}));
        pre_parts.push_back(mx::slice(pre_in, {src_starts[i], 0}, {src_starts[i] + lens[i], hc_mult}));
    }
    return {mx::concatenate(h_parts, 0), mx::concatenate(pre_parts, 0)};
}

namespace {

struct CohortRouteMasks {
    std::vector<std::vector<uint8_t>> storage;
    std::vector<const std::vector<uint8_t>*> lane_masks;
    bool all_non_bos = false;
};

CohortRouteMasks build_cohort_route_masks(const Model& model,
                                          std::span<Session* const> sessions,
                                          std::span<const std::span<const int32_t>> lane_tokens,
                                          std::span<const std::vector<uint8_t>* const> lane_image_masks) {
    CohortRouteMasks out;
    const size_t width = sessions.size();
    if (!model.has_bos_sink_guard) {
        out.lane_masks.assign(lane_image_masks.begin(), lane_image_masks.end());
        return out;
    }
    const int bos_id = model.config.bos_token_id;
    bool all_non_bos = true;
    bool any_non_default = false;
    for (size_t i = 0; i < width; ++i) {
        const bool guard = sessions[i]->bos_sink_guard;
        const auto tokens = lane_tokens[i];
        const auto* img = lane_image_masks[i];
        if (!guard) {
            all_non_bos = false;
        }
        for (size_t t = 0; t < tokens.size(); ++t) {
            const bool is_img = img != nullptr && t < img->size() && (*img)[t] != 0;
            if (is_img) {
                all_non_bos = false;
                any_non_default = true;
            } else if (guard && tokens[t] != bos_id) {
                any_non_default = true;
            } else {
                all_non_bos = false;
            }
        }
    }
    out.lane_masks.assign(width, nullptr);
    if (all_non_bos) {
        out.all_non_bos = true;
        return out;
    }
    if (!any_non_default) {
        return out;
    }
    out.storage.resize(width);
    for (size_t i = 0; i < width; ++i) {
        const bool guard = sessions[i]->bos_sink_guard;
        const auto tokens = lane_tokens[i];
        const auto* img = lane_image_masks[i];
        bool lane_has_non_default = false;
        for (size_t t = 0; t < tokens.size(); ++t) {
            const bool is_img = img != nullptr && t < img->size() && (*img)[t] != 0;
            if (is_img || (guard && tokens[t] != bos_id)) {
                lane_has_non_default = true;
                break;
            }
        }
        if (!lane_has_non_default) {
            continue;
        }
        auto& dst = out.storage[i];
        dst.resize(tokens.size(), kRouteRowDefault);
        for (size_t t = 0; t < tokens.size(); ++t) {
            const bool is_img = img != nullptr && t < img->size() && (*img)[t] != 0;
            if (is_img) {
                dst[t] = kRouteRowImage;
            } else if (guard && tokens[t] != bos_id) {
                dst[t] = kRouteRowNonBos;
            }
        }
        out.lane_masks[i] = &dst;
    }
    return out;
}

void begin_profile(std::optional<ProfileScope>& scope, std::span<Session* const> sessions,
                   const Config& cfg, bool prefill, bool instrument = true) {
    if (!sessions.front()->profiling) return;
    std::shared_ptr<ProfileRun> run;
    for (auto* session : sessions) {
        auto& lane = prefill ? session->prefill_profile : session->generation_profile;
        if (prefill) session->generation_profile.reset();
        else session->prefill_profile.reset();
        ProfileRun::join(run, lane);
    }
    if (!run) run = std::make_shared<ProfileRun>(prefill, cfg.prefill_chunk_rows, cfg.has_dspark());
    for (auto* session : sessions) {
        auto& lane = prefill ? session->prefill_profile : session->generation_profile;
        if (!lane) lane = run;
    }
    scope.emplace(std::move(run), prefill, instrument);
    scope->totals.max_width = sessions.size();
}

void finish_prefill_profile(std::optional<ProfileScope>& scope, std::span<Session* const> sessions,
                            std::span<const PrefillSegment> segments) {
    if (!scope) return;
    scope.reset();
    for (size_t i = 0; i < sessions.size(); ++i) {
        if (segments[i].emit_logits) sessions[i]->prefill_profile.reset();
    }
}

// Readout at Layer (num_layers - 1) exit:
// Uses the last layer's learned FFN pre_mix (NEVER hardcoded [1, 0, 0, 0]) -> final_norm -> head.
// Retain native logits when only the greedy verifier consumes them.
Array final_readout(const Model& model,
                    const Array& h,
                    const Array& final_pre_mix,
                    bool exact_lanes,
                    bool allow_bf16 = false) {
    const Config& cfg = model.config;
    auto normed = hc_pre_norm(h, final_pre_mix, model.weights.get(model.key("norm.weight")), cfg.norm_eps);
    profile_materialize(normed);
    auto logits = decode_linear(model.weights, normed, model.key("head"), exact_lanes, 0, allow_bf16);
    const bool keep_bf16 = allow_bf16 && logits.dtype() == mx::bfloat16;
    if (keep_bf16) ++verify_bf16_readout_calls;
    auto result = keep_bf16 || logits.dtype() == mx::float32 ? logits : mx::astype(logits, mx::float32);
    profile_eval(ProfilePhase::lm_head, result);
    return result;
}

Array attention_single_row_cohort(const Model& model,
                                  int layer,
                                  const std::string& attn_prefix,
                                  const Array& x,
                                  const Array& q,
                                  const Array& wkv_raw,
                                  const std::optional<Array>& iq,
                                  const std::optional<Array>& iw,
                                  const std::vector<int>& starts,
                                  const Array& positions,
                                  const Array& inv_freqs,
                                  const std::vector<Session*>& sessions,
                                  std::vector<LaneSharedAttn>& shared_attns,
                                  bool exact_lanes,
                                  int swa_valid_start, bool shard_prefill,
                                  const PrecomputedOwnerProjection* precomputed_owner = nullptr) {
    const auto& cfg = model.config;
    const auto& weights = model.weights;
    const int width = x.shape(0);
    const int ratio = cfg.compress_ratio(layer);
    const auto rotate = [&](const Array& rows, bool inverse = false) {
        return rope::apply_partial_traditional_gpu(rows, inv_freqs, positions, cfg.rope_head_dim, inverse);
    };
    const Array q_rot = rope::apply_q_tail_rope_gpu(q, cfg.num_heads, inv_freqs, positions, cfg.rope_head_dim);
    std::vector<PagedSwaRing*> swa_rings;
    swa_rings.reserve(static_cast<size_t>(width));
    for (int i = 0; i < width; ++i) {
        swa_rings.push_back(&sessions[static_cast<size_t>(i)]->swa_rings[static_cast<size_t>(layer)]);
    }
    const SwaKvNorm kv_norm{weights.get(attn_prefix + ".kv_norm.weight"), cfg.norm_eps};
    std::vector<Array> swa_sources = swa_write_cohort_gpu(
        wkv_raw, inv_freqs, starts, swa_rings, cfg.rope_head_dim, cfg.swa_main_group_size, &kv_norm);

    std::vector<Array> roots;
    auto* profile_roots = active_profile ? &roots : nullptr;
    if (profile_roots) {
        roots.reserve(width * 3);
        roots.push_back(q_rot);
        roots.insert(roots.end(), swa_sources.begin(), swa_sources.end());
        profile_eval(ProfilePhase::swa_write, roots);
        roots.clear();
    }

    if (ratio > 0 && cfg.is_kv_source(layer)) {
        append_owner_projection_cohort(x, starts, std::vector<int>(starts.size(), 1), layer, sessions, weights,
                                       attn_prefix, exact_lanes, inv_freqs, profile_roots,
                                       batch_kv_append_enabled(), precomputed_owner);
        if (profile_roots && !roots.empty()) {
            profile_eval(ProfilePhase::kv_append, roots);
            roots.clear();
        }
    }

    std::optional<Array> iq_rot;
    if (iq && std::any_of(starts.begin(), starts.end(), [ratio](int start) { return start + 1 >= ratio; })) {
        iq_rot = stock_indexer_control()
                     ? quant::fp4_ue8m0_bf16_gpu(rotate(*iq), cfg.index_k_group_size)
                     : indexer_query_rope_fp4_gpu(*iq, inv_freqs, positions, cfg.rope_head_dim,
                                                  cfg.index_k_group_size);
        profile_eval(ProfilePhase::indexer_query, *iq_rot, *iw);
    }

    auto globals = attention_select_globals_single_row_cohort_batched(
        iq_rot ? &*iq_rot : nullptr, iw ? &*iw : nullptr, starts, layer,
        sessions, shared_attns, shard_prefill, profile_roots);
    std::vector<SparseAttnLane> split_lanes;
    split_lanes.reserve(width);
    const Array empty_q(0.0f);
    for (int i = 0; i < width; ++i) {
        const auto& session = *sessions[i];
        const auto& shared = shared_attns[i];
        auto& [global, topk, has_global] = globals.lanes[static_cast<size_t>(i)];
        split_lanes.push_back({
            empty_q,
            std::move(swa_sources[i]), std::move(global), std::move(topk), inv_freqs,
            starts[i], cfg.window_size, session.swa_rings[static_cast<size_t>(layer)].ring_size(),
            std::max(swa_valid_start, shared.swa_valid_start), 0, true, has_global});
    }
    if (profile_roots && !roots.empty()) profile_eval(ProfilePhase::indexer_score_topk, roots);

    return sparse_attn_split_gpu(
        split_lanes, weights.get(attn_prefix + ".attn_sink"),
        cfg.swa_main_group_size, cfg.global_kv_group_size,
        &q_rot, globals.batched_topk ? &*globals.batched_topk : nullptr,
        &inv_freqs, cfg.rope_head_dim);
}

std::pair<Array, Array> run_layer_cohort(const Model& model,
                                         int layer,
                                         const Array& inv_freqs,
                                         const Array& h_in,
                                         const Array& pre_mix_in,
                                         std::vector<Session*>& sessions,
                                         const std::vector<int>& start_positions,
                                         const std::vector<int>& lane_lengths,
                                         const std::vector<const std::vector<uint8_t>*>& lane_image_masks,
                                         std::vector<LaneSharedAttn>& shared_attns,
                                         const EngramBatchInput* engram_inputs,
                                         bool exact_lanes,
                                         bool skip_owner_compress,
                                         int swa_valid_start = 0,
                                         bool single_row_mqa8 = false,
                                         std::span<const size_t> caller_by_lane = {},
                                         bool split_attn = false,
                                         Array* tap_out = nullptr,
                                         bool nax_sparse_prefill = false,
                                         bool shard_prefill = false,
                                         HessianTap* hessian_tap = nullptr,
                                         const Array* batch_positions = nullptr,
                                         bool all_non_bos = false,
                                         std::span<const int> original_lengths = {},
                                         bool capture_raw_tap = false,
                                         bool prefill_int8 = false,
                                         const FfnPostInput* ffn_post_in = nullptr,
                                         FfnPostInput* deferred_ffn_post_out = nullptr) {
    const Config& cfg = model.config;
    const std::string lp = model.layer_key(layer);
    Array h = h_in;
    bool fused_entry_post = ffn_post_in != nullptr;
    auto materialize_entry_h = [&] {
        if (fused_entry_post) {
            h = hc_post(ffn_post_in->ffn_out, ffn_post_in->residual,
                        ffn_post_in->post, ffn_post_in->comb);
            fused_entry_post = false;
        }
    };
    auto* profile = active_profile;
    double* layer_ms = nullptr;
    if (profile && profile->prefill()) {
        const int split = cfg.candidate_source_layer > 0 ? cfg.candidate_source_layer : cfg.num_layers / 2;
        layer_ms = layer < split ? &profile->totals.encoder_ms : &profile->totals.decoder_ms;
    }
    ProfileTimer layer_timer(layer_ms);
    const trellis::PrefillInt8Scope trellis_linear_prefill_int8_scope(prefill_int8);
    const trellis_moe::PrefillInt8Scope trellis_moe_prefill_int8_scope(prefill_int8);

    if (cfg.has_engram(layer) && engram_inputs != nullptr) {
        const int eng_idx = cfg.engram_layer_index(layer);
        const auto eng_in = [&] {
            ProfileTimer wait(profile ? &profile->totals.phase(ProfilePhase::engram_wait) : nullptr);
            return engram_inputs->resolve(layer, eng_idx, caller_by_lane, lane_lengths);
        }();
        if (eng_in) {
            materialize_entry_h();
            profile_materialize(h);
            h = apply_engram(h, *eng_in, model.weights, lp, cfg, exact_lanes);
            profile_eval(ProfilePhase::engram_merge, h);
            if (engram_inputs->consumed) {
                engram_inputs->consumed(eng_idx);
            }
        }
    }

    if (tap_out != nullptr) {
        materialize_entry_h();
        *tap_out = capture_raw_tap ? h : fold_tap_mean_bf16(h);
    }

    auto [attn_mix, x_attn] = [&]() -> HcMixAndPreNorm {
        if (fused_entry_post) {
            auto chained = hc_post_mixes_and_pre_norm(
                ffn_post_in->ffn_out, ffn_post_in->residual,
                ffn_post_in->post, ffn_post_in->comb,
                model.weights.get(lp + ".hc_attn_fn"),
                model.weights.get(lp + ".hc_attn_scale"),
                model.weights.get(lp + ".hc_attn_base"),
                pre_mix_in, model.weights.get(lp + ".attn_norm.weight"), cfg, exact_lanes);
            h = std::move(chained.h_mid);
            return {std::move(chained.mix), std::move(chained.x_norm)};
        }
        return hc_mixes_and_pre_norm(
            h, model.weights.get(lp + ".hc_attn_fn"),
            model.weights.get(lp + ".hc_attn_scale"),
            model.weights.get(lp + ".hc_attn_base"),
            pre_mix_in, model.weights.get(lp + ".attn_norm.weight"), cfg, exact_lanes);
    }();

    profile_materialize(x_attn, attn_mix.pre, attn_mix.post, attn_mix.comb);
    const std::string ap = lp + ".attn";
    const int total_n = x_attn.shape(0);
    const int original_rows = std::accumulate(original_lengths.begin(), original_lengths.end(), 0);
    const auto project_attn_dense = [&](const Array& in, const std::string& key) {
        return decode_linear(model.weights, in, key, exact_lanes, original_rows);
    };
    const int ratio = cfg.compress_ratio(layer);
    const bool verify_split =
        split_attn &&
        sparse_attn_split_supported(cfg.num_heads, cfg.head_dim, cfg.swa_main_group_size,
                                    cfg.global_kv_group_size);
    const bool single_rows = total_n == static_cast<int>(sessions.size()) &&
        std::all_of(lane_lengths.begin(), lane_lengths.end(), [](int len) { return len == 1; });
    const bool ragged_split = verify_split && exact_lanes && !single_rows &&
        (ratio > 0 || (ratio == 0 && ragged_ratio0_batch_enabled())) &&
        total_n <= MAX_COHORT_VERIFY_ROWS;
    const bool cohort_split = (verify_split && single_rows) || (ragged_split && sessions.size() > 1);
    const bool single_row_nax_cohort = single_rows && sessions.size() == 1 && !stock_indexer_control() &&
        indexer_nax_route(mx::bfloat16, cfg.index_n_heads, cfg.index_head_dim, cfg.index_k_group_size);
    const bool batch_single_rows = batch_positions && cohort_split && single_rows &&
        ((exact_lanes && sessions.size() > 1) || single_row_nax_cohort) &&
        !skip_owner_compress && std::all_of(sessions.begin(), sessions.end(), [&](const Session* session) {
            const auto& ring = session->swa_rings[static_cast<size_t>(layer)];
            return !session->cone.active && ring.ring_size() > cfg.window_size;
        });

    const bool batch_ragged_swa = !sessions.empty() && total_n > 0 && [&] {
        int sum = 0;
        for (size_t i = 0; i < sessions.size(); ++i) {
            const int len = lane_lengths[i];
            if (len <= 0) return false;
            const auto& session = *sessions[i];
            const auto& ring = session.swa_rings[static_cast<size_t>(layer)];
            if (session.cone.active || len > ring.ring_size() - cfg.window_size) return false;
            sum += len;
        }
        return sum == total_n;
    }();
    // Without the NAX Indexer, reuse the single-stream dequantized keys across rows.
    const bool batch_ragged_cohort = ragged_split && !skip_owner_compress && batch_ragged_swa &&
        (sessions.size() > 1 || ratio == 0 || (!stock_indexer_control() &&
         indexer_nax_route(mx::bfloat16, cfg.index_n_heads, cfg.index_head_dim, cfg.index_k_group_size)));
    const bool any_indexer_vis = [&] {
        for (size_t i = 0; i < sessions.size(); ++i) {
            if (start_positions[i] + lane_lengths[i] >= ratio) return true;
        }
        return false;
    }();
    const bool need_indexer_query = ratio > 0 && cfg.is_index_source(layer) &&
        ((!batch_single_rows && !batch_ragged_cohort) || any_indexer_vis);
    const bool can_precompute_owner_comp =
        (ratio == 2 || (ratio == 1 && owner_ratio1_siblings_enabled())) &&
        cfg.is_kv_source(layer) && !skip_owner_compress && total_n > 0 &&
        (!exact_lanes || batch_single_rows || batch_ragged_cohort || sessions.size() == 1);

    const auto* wq_a_tr = model.weights.trellis_linear(ap + ".wq_a");
    const auto* wkv_tr = model.weights.trellis_linear(ap + ".wkv");
    const auto* comp_wkv_tr =
        (can_precompute_owner_comp && wq_a_tr != nullptr && wkv_tr != nullptr)
            ? model.weights.trellis_linear(ap + ".compressor.wkv")
            : nullptr;
    const auto* comp_wgate_tr =
        (ratio == 2 && comp_wkv_tr != nullptr)
            ? model.weights.trellis_linear(ap + ".compressor.wgate")
            : nullptr;
    Array wq_a_out(0.0f);
    std::optional<Array> wkv_raw_opt;
    std::optional<PrecomputedOwnerProjection> precomputed_owner;
    if (wq_a_tr != nullptr && wkv_tr != nullptr && comp_wkv_tr != nullptr && comp_wgate_tr != nullptr) {
        const std::array<const TrellisLinearEntry*, 4> sibs{wq_a_tr, wkv_tr, comp_wkv_tr, comp_wgate_tr};
        auto outs = trellis::project_siblings(sibs, x_attn);
        wq_a_out = std::move(outs[0]);
        wkv_raw_opt = std::move(outs[1]);
        auto comp_kv = outs[2].dtype() == mx::float32 ? std::move(outs[2]) : mx::astype(outs[2], mx::float32);
        auto comp_gate = outs[3].dtype() == mx::float32 ? std::move(outs[3]) : mx::astype(outs[3], mx::float32);
        precomputed_owner.emplace(PrecomputedOwnerProjection{std::move(comp_kv), std::move(comp_gate)});
    } else if (ratio == 1 && wq_a_tr != nullptr && wkv_tr != nullptr && comp_wkv_tr != nullptr) {
        const std::array<const TrellisLinearEntry*, 3> sibs{wq_a_tr, wkv_tr, comp_wkv_tr};
        auto outs = trellis::project_siblings(sibs, x_attn);
        wq_a_out = std::move(outs[0]);
        wkv_raw_opt = std::move(outs[1]);
        precomputed_owner.emplace(PrecomputedOwnerProjection{std::move(outs[2]), std::nullopt});
        owner_ratio1_sibling_calls().fetch_add(1, std::memory_order_relaxed);
    } else if (wq_a_tr != nullptr && wkv_tr != nullptr) {
        const std::array<const TrellisLinearEntry*, 2> sibs{wq_a_tr, wkv_tr};
        auto outs = trellis::project_siblings(sibs, x_attn);
        wq_a_out = std::move(outs[0]);
        wkv_raw_opt = std::move(outs[1]);
    } else {
        wq_a_out = project_attn_dense(x_attn, ap + ".wq_a");
    }
    const Array& q_norm_w = model.weights.get(ap + ".q_norm.weight");
    const auto* wq_b_tr = model.weights.trellis_linear(ap + ".wq_b");
    const auto* idx_wq_b_tr = (need_indexer_query && wq_b_tr != nullptr)
                                  ? model.weights.trellis_linear(ap + ".indexer.wq_b")
                                  : nullptr;
    Array qr_all(0.0f);
    std::optional<Array> q_flat;
    std::optional<Array> iq_proj_opt;
    if (auto fused = trellis::try_rms_norm_project_512(
            wq_b_tr, idx_wq_b_tr, wq_a_out, q_norm_w, cfg.norm_eps,
            need_indexer_query && idx_wq_b_tr == nullptr)) {
        if (fused->normed) {
            qr_all = std::move(*fused->normed);
        }
        q_flat = std::move(fused->primary);
        iq_proj_opt = std::move(fused->sibling);
    } else {
        qr_all = rms_norm(wq_a_out, q_norm_w, cfg.norm_eps);
        if (wq_b_tr != nullptr && idx_wq_b_tr != nullptr) {
            const std::array<const TrellisLinearEntry*, 2> sibs{wq_b_tr, idx_wq_b_tr};
            auto outs = trellis::project_siblings(sibs, qr_all);
            q_flat = std::move(outs[0]);
            iq_proj_opt = std::move(outs[1]);
        } else {
            q_flat = project_attn_dense(qr_all, ap + ".wq_b");
        }
    }
    const auto wkv_raw = wkv_raw_opt ? std::move(*wkv_raw_opt) : project_attn_dense(x_attn, ap + ".wkv");

    // The SWA write applies `kv_norm` itself on the batched routes, where it is the only reader of `wkv`.
    const SwaKvNorm kv_norm{model.weights.get(ap + ".kv_norm.weight"), cfg.norm_eps};
    const bool fused_kv_norm = batch_single_rows || batch_ragged_swa;
    const auto wkv_all = fused_kv_norm ? wkv_raw : rms_norm(wkv_raw, kv_norm.weight, kv_norm.eps);
    profile_eval(ProfilePhase::attn_dense, *q_flat, wkv_all);

    std::optional<Array> iq_all;
    std::optional<Array> iw_all;
    if (need_indexer_query) {
        const std::string idx_p = ap + ".indexer";
        iq_all = mx::reshape(
            iq_proj_opt ? std::move(*iq_proj_opt) : project_attn_dense(qr_all, idx_p + ".wq_b"),
            {total_n, cfg.index_n_heads, cfg.index_head_dim});
        const float w_scale = 1.0f / std::sqrt(static_cast<float>(cfg.index_head_dim) *
                                               static_cast<float>(cfg.index_n_heads));
        iw_all = mx::astype(
            mx::multiply(decode_linear(model.weights, x_attn, idx_p + ".weights_proj", exact_lanes,
                                       original_rows),
                         Array(w_scale, mx::bfloat16)),
            mx::bfloat16);
        if (!batch_single_rows && !batch_ragged_cohort) {
            profile_eval(ProfilePhase::indexer_query, *iq_all, *iw_all);
        }
    }

    // Set VESPERFORGE_DSV41_WOA_INPUT_FUSED=0 to use standalone inverse RoPE and quantization.
    const char* woa_input_control = std::getenv("VESPERFORGE_DSV41_WOA_INPUT_FUSED");
    const bool fused_woa_input = !exact_lanes && !verify_split && total_n > 1 &&
        (!woa_input_control || std::string_view(woa_input_control) != "0");

    const auto output = prefill_cohort_output(cfg, lane_lengths, fused_woa_input, nax_sparse_prefill,
                                              fused_woa_input && model.weights.has_trellis_projection(ap + ".wo_b"));
    const std::vector<Array> o_parts = [&]() -> std::vector<Array> {
        if (batch_single_rows) {
            Array q_in = std::move(*q_flat);
            q_flat.reset();
            return {attention_single_row_cohort(model, layer, ap, x_attn, q_in, wkv_all, iq_all, iw_all,
                                                start_positions, *batch_positions, inv_freqs, sessions,
                                                shared_attns, exact_lanes, swa_valid_start,
                                                shard_prefill,
                                                precomputed_owner ? &*precomputed_owner : nullptr)};
        }
        std::vector<Array> batched_swa_sources;
        std::optional<Array> local_positions;
        const Array* pos_ptr = (batch_positions && batch_positions->shape(0) == total_n)
                                   ? batch_positions
                                   : nullptr;
        if (pos_ptr == nullptr && total_n > 0) {
            std::vector<int32_t> pos_vals;
            pos_vals.reserve(static_cast<size_t>(total_n));
            for (size_t i = 0; i < sessions.size(); ++i) {
                for (int r = 0; r < lane_lengths[i]; ++r) {
                    pos_vals.push_back(start_positions[i] + r);
                }
            }
            local_positions.emplace(pos_vals.data(), mx::Shape{total_n}, mx::int32);
            pos_ptr = &*local_positions;
        }
        // Rotate the unaliased projection in place so prefill and decode skip copying the NOPE channels.
        const Array q_all_rot = [&] {
            Array q_in = std::move(*q_flat);
            q_flat.reset();
            if (total_n > 0) {
                return rope::apply_q_tail_rope_gpu(q_in, cfg.num_heads, inv_freqs, *pos_ptr, cfg.rope_head_dim);
            }
            return mx::reshape(q_in, {0, cfg.num_heads, cfg.head_dim});
        }();
        if (batch_ragged_swa) {
            std::vector<PagedSwaRing*> swa_rings;
            swa_rings.reserve(sessions.size());
            for (Session* session : sessions) {
                swa_rings.push_back(&session->swa_rings[static_cast<size_t>(layer)]);
            }
            batched_swa_sources = swa_write_cohort_gpu(
                wkv_all, inv_freqs, start_positions, lane_lengths, swa_rings,
                cfg.rope_head_dim, cfg.swa_main_group_size, &kv_norm);
            if (active_profile) {
                std::vector<Array> roots;
                roots.reserve(sessions.size() + 1u);
                roots.push_back(q_all_rot);
                roots.insert(roots.end(), batched_swa_sources.begin(), batched_swa_sources.end());
                profile_eval(ProfilePhase::swa_write, roots);
            }
        }
        if (batch_ragged_cohort) {
            if (ratio == 0) {
                ragged_ratio0_batch_calls().fetch_add(1, std::memory_order_relaxed);
            }
            std::vector<Array> roots;
            auto* profile_roots = active_profile ? &roots : nullptr;
            if (ratio > 0 && cfg.is_kv_source(layer)) {
                append_owner_projection_cohort(x_attn, start_positions, lane_lengths, layer, sessions,
                                               model.weights, ap, true, inv_freqs, profile_roots,
                                               batch_kv_append_enabled(),
                                               precomputed_owner ? &*precomputed_owner : nullptr);
                precomputed_owner.reset();
                if (profile_roots && !roots.empty()) {
                    profile_eval(ProfilePhase::kv_append, roots);
                    roots.clear();
                }
            }

            std::optional<Array> iq_rot;
            if (iq_all && any_indexer_vis) {
                iq_rot = stock_indexer_control()
                             ? quant::fp4_ue8m0_bf16_gpu(
                                   rope::apply_partial_traditional_gpu(*iq_all, inv_freqs, *pos_ptr,
                                                                       cfg.rope_head_dim, false),
                                   cfg.index_k_group_size)
                             : indexer_query_rope_fp4_gpu(*iq_all, inv_freqs, *pos_ptr, cfg.rope_head_dim,
                                                          cfg.index_k_group_size);
                profile_eval(ProfilePhase::indexer_query, *iq_rot, *iw_all);
            }

            auto globals = attention_select_globals_ragged_cohort_batched(
                iq_rot ? &*iq_rot : nullptr, iw_all ? &*iw_all : nullptr,
                start_positions, lane_lengths, layer, sessions, shared_attns,
                shard_prefill, profile_roots);
            std::vector<SparseAttnLane> split_lanes;
            split_lanes.reserve(static_cast<size_t>(total_n));
            const Array empty_q(0.0f);
            int row_idx = 0;
            for (size_t i = 0; i < sessions.size(); ++i) {
                const auto& session = *sessions[i];
                const auto& shared = shared_attns[i];
                const int len = lane_lengths[i];
                const int ring_size = session.swa_rings[static_cast<size_t>(layer)].ring_size();
                const int eff_swa_valid = (len > 1) ? shared.swa_valid_start
                                                    : std::max(swa_valid_start, shared.swa_valid_start);
                for (int r = 0; r < len; ++r, ++row_idx) {
                    auto& [global, topk, has_global] = globals.lanes[static_cast<size_t>(row_idx)];
                    split_lanes.push_back({
                        empty_q,
                        batched_swa_sources[i], std::move(global), std::move(topk), inv_freqs,
                        start_positions[i] + r, cfg.window_size, ring_size,
                        eff_swa_valid, 0, true, has_global});
                }
            }
            if (profile_roots && !roots.empty()) profile_eval(ProfilePhase::indexer_score_topk, roots);

            return {sparse_attn_split_gpu(
                split_lanes, model.weights.get(ap + ".attn_sink"),
                cfg.swa_main_group_size, cfg.global_kv_group_size,
                &q_all_rot, globals.batched_topk ? &*globals.batched_topk : nullptr,
                &inv_freqs, cfg.rope_head_dim)};
        }
        bool lane_skip_owner_compress = skip_owner_compress;
        if (!exact_lanes && !skip_owner_compress && ratio > 0 && cfg.is_kv_source(layer) && total_n > 0) {
            std::vector<Session*> active_sessions;
            std::vector<int> active_starts;
            std::vector<int> active_lengths;
            active_sessions.reserve(sessions.size());
            active_starts.reserve(sessions.size());
            active_lengths.reserve(sessions.size());
            for (size_t i = 0; i < sessions.size(); ++i) {
                if (lane_lengths[i] <= 0) continue;
                active_sessions.push_back(sessions[i]);
                active_starts.push_back(start_positions[i]);
                active_lengths.push_back(lane_lengths[i]);
            }
            if (!active_sessions.empty()) {
                std::vector<Array> roots;
                auto* profile_roots = active_profile ? &roots : nullptr;
                append_owner_projection_cohort(x_attn, active_starts, active_lengths, layer, active_sessions,
                                               model.weights, ap, false, inv_freqs, profile_roots,
                                               batch_kv_append_enabled(),
                                               precomputed_owner ? &*precomputed_owner : nullptr);
                precomputed_owner.reset();
                if (profile_roots && !roots.empty()) {
                    profile_eval(ProfilePhase::kv_append, roots);
                }
                lane_skip_owner_compress = true;
            }
        }
        std::vector<Array> o_parts;
        o_parts.reserve(sessions.size());
        std::vector<SparseAttnLane> split_lanes;
        if (cohort_split) split_lanes.reserve(static_cast<size_t>(total_n));
        int offset = 0;
        for (size_t i = 0; i < sessions.size(); ++i) {
            const int len = lane_lengths[i];
            if (len <= 0) continue;
            const bool single = (sessions.size() == 1 && offset == 0 && len == total_n);
            auto x_lane = single ? x_attn : mx::slice(x_attn, {offset, 0}, {offset + len, cfg.hidden_size});
            auto q_lane = single ? q_all_rot : mx::slice(q_all_rot, {offset, 0, 0}, {offset + len, cfg.num_heads, cfg.head_dim});
            std::optional<Array> iq_lane;
            std::optional<Array> iw_lane;
            if (iq_all.has_value()) {
                iq_lane = single ? *iq_all
                                 : mx::slice(*iq_all, {offset, 0, 0},
                                             {offset + len, cfg.index_n_heads, cfg.index_head_dim});
                iw_lane = single ? *iw_all : mx::slice(*iw_all, {offset, 0}, {offset + len, cfg.index_n_heads});
            }
            const bool exact_multi_row = exact_lanes && len > 1;
            const auto* lane_owner = (single && precomputed_owner) ? &*precomputed_owner : nullptr;
            if (batch_ragged_swa) {
                const Array& swa_src = batched_swa_sources[i];
                if (cohort_split) {
                    if (exact_multi_row) {
                        auto rows = attention_prepare_exact_rows_after_swa(
                            x_lane, q_lane, swa_src, iq_lane, iw_lane,
                            start_positions[i], layer, *sessions[i], shared_attns[i],
                            model.weights, lp, inv_freqs, lane_owner);
                        for (auto& row : rows) split_lanes.push_back(std::move(row));
                    } else {
                        split_lanes.push_back(attention_prepare_lane_after_swa(
                            x_lane, std::move(q_lane), swa_src, 0, true, iq_lane, iw_lane,
                            start_positions[i], layer, *sessions[i], shared_attns[i],
                            model.weights, lp, inv_freqs, exact_lanes, lane_skip_owner_compress,
                            swa_valid_start, shard_prefill, lane_owner));
                    }
                } else if (exact_multi_row) {
                    const auto rows = attention_prepare_exact_rows_after_swa(
                        x_lane, q_lane, swa_src, iq_lane, iw_lane,
                        start_positions[i], layer, *sessions[i], shared_attns[i],
                        model.weights, lp, inv_freqs, lane_owner);
                    o_parts.push_back(attention_run_exact_rows(
                        rows, start_positions[i], cfg, model.weights.get(ap + ".attn_sink"),
                        single_row_mqa8, verify_split));
                } else if (verify_split && len == 1) {
                    const auto lane = attention_prepare_lane_after_swa(
                        x_lane, std::move(q_lane), swa_src, 0, true, iq_lane, iw_lane,
                        start_positions[i], layer, *sessions[i], shared_attns[i],
                        model.weights, lp, inv_freqs, exact_lanes, lane_skip_owner_compress,
                        swa_valid_start, shard_prefill, lane_owner);
                    const auto o_lane = sparse_attn_split_gpu(
                        {&lane, 1}, model.weights.get(ap + ".attn_sink"),
                        cfg.swa_main_group_size, cfg.global_kv_group_size,
                        nullptr, nullptr, &lane.inv_freqs, cfg.rope_head_dim);
                    o_parts.push_back(o_lane);
                } else {
                    const auto lane = attention_prepare_lane_after_swa(
                        x_lane, std::move(q_lane), swa_src, 0, true, iq_lane, iw_lane,
                        start_positions[i], layer, *sessions[i], shared_attns[i],
                        model.weights, lp, inv_freqs, exact_lanes, lane_skip_owner_compress,
                        swa_valid_start, shard_prefill, lane_owner);
                    o_parts.push_back(attention_run_lane(
                        lane, cfg, model.weights.get(ap + ".attn_sink"),
                        single_row_mqa8, nax_sparse_prefill, output));
                }
            } else {
                auto wkv_lane = single ? wkv_all : mx::slice(wkv_all, {offset, 0}, {offset + len, cfg.head_dim});
                if (cohort_split) {
                    if (exact_multi_row) {
                        auto rows = attention_prepare_exact_rows(x_lane, q_lane, wkv_lane, iq_lane, iw_lane,
                                                                 start_positions[i], layer, *sessions[i],
                                                                 shared_attns[i], model.weights, lp, inv_freqs,
                                                                 lane_owner);
                        for (auto& row : rows) split_lanes.push_back(std::move(row));
                    } else {
                        split_lanes.push_back(attention_prepare_lane(x_lane, q_lane, wkv_lane, iq_lane, iw_lane,
                                                                     start_positions[i], layer, *sessions[i],
                                                                     shared_attns[i], model.weights, lp, inv_freqs,
                                                                     exact_lanes, lane_skip_owner_compress, swa_valid_start,
                                                                     shard_prefill, lane_owner));
                    }
                } else if (exact_multi_row) {
                    o_parts.push_back(attention_forward_exact_rows(x_lane, q_lane, wkv_lane, iq_lane, iw_lane,
                                                                   start_positions[i], layer, *sessions[i],
                                                                   shared_attns[i], model.weights, lp, inv_freqs,
                                                                   single_row_mqa8, verify_split,
                                                                   lane_owner));
                } else if (verify_split && len == 1) {
                    const auto lane = attention_prepare_lane(x_lane, q_lane, wkv_lane, iq_lane, iw_lane,
                                                             start_positions[i], layer, *sessions[i],
                                                             shared_attns[i], model.weights, lp, inv_freqs,
                                                             exact_lanes, lane_skip_owner_compress, swa_valid_start,
                                                             shard_prefill, lane_owner);
                    const auto o_lane = sparse_attn_split_gpu({&lane, 1}, model.weights.get(ap + ".attn_sink"),
                                                              cfg.swa_main_group_size, cfg.global_kv_group_size, nullptr,
                                                              nullptr, &lane.inv_freqs, cfg.rope_head_dim);
                    o_parts.push_back(o_lane);
                } else {
                    o_parts.push_back(attention_forward_lane(x_lane, q_lane, wkv_lane, iq_lane, iw_lane,
                                                             start_positions[i], layer, *sessions[i],
                                                             shared_attns[i], model.weights, lp, inv_freqs,
                                                             exact_lanes, lane_skip_owner_compress, swa_valid_start,
                                                             single_row_mqa8, nax_sparse_prefill, shard_prefill,
                                                             output, lane_owner));
                }
            }
            offset += len;
        }
        if (cohort_split) {
            if (!single_rows && ratio == 0) {
                ragged_ratio0_batch_calls().fetch_add(1, std::memory_order_relaxed);
            }
            const Array* batched_q = (static_cast<int>(split_lanes.size()) == total_n)
                                         ? &q_all_rot
                                         : nullptr;
            o_parts.push_back(sparse_attn_split_gpu(split_lanes, model.weights.get(ap + ".attn_sink"),
                                                    cfg.swa_main_group_size, cfg.global_kv_group_size, batched_q,
                                                    nullptr, &split_lanes.front().inv_freqs, cfg.rope_head_dim));
        }
        return o_parts;
    }();
    precomputed_owner.reset();
    const Array woa_input = assemble_prefill_cohort_woa_input(
        o_parts, output, cfg, lane_lengths, start_positions, inv_freqs, total_n);
    profile_eval(ProfilePhase::sparse_attn, woa_input);
    Array attn_out = attention_output_proj_cohort(woa_input, model.weights, ap, cfg, exact_lanes,
                                                  model.woa8_policy(layer), fused_woa_input,
                                                  original_rows);
    profile_eval(ProfilePhase::attn_dense, attn_out);
    const AttnPostInput attn_post{attn_out, attn_mix.post, attn_mix.comb};
    return block_ffn_cohort(h, attn_mix.pre, lane_lengths, lane_image_masks,
                            model.weights, lp, cfg, exact_lanes, hessian_tap,
                            model.bos_sink_bias_for_layer(layer), all_non_bos, &attn_post,
                            original_lengths, original_rows, deferred_ffn_post_out,
                            nax_sparse_prefill);
}

void append_ratio2_roots(const Session& session, std::vector<Array>& roots, bool unsubmitted_only = false) {
    const auto append = [&](const Array& kv, const Array& scores) {
        if (!unsubmitted_only || kv.has_primitive()) roots.push_back(kv);
        if (!unsubmitted_only || scores.has_primitive()) roots.push_back(scores);
    };
    for (const auto& pending : session.ratio2_pending) {
        if (pending.has_pending) append(*pending.kv_f32, *pending.score_f32);
    }
    if (session.active_step) {
        for (const auto& tape : session.active_step->ratio2_tape) {
            for (const auto& entry : tape) append(entry.kv_f32, entry.score_f32);
        }
    }
}

void append_state_roots(const Session& session, std::vector<Array>& roots) {
    const int layers = session.cone.active ? session.config.candidate_source_layer : session.config.num_layers;
    for (int l = 0; l < layers; ++l) roots.push_back(session.swa_rings[l].ring_array());
    if (!session.cone.active) {
        for (const auto& ring : session.dspark_rings) {
            roots.push_back(ring.ring_array());
        }
    }
    for (const auto& pool : session.global_pools) {
        if (const auto* slab = pool.page_ptr(0)) {
            roots.push_back(slab->main_bytes);
            roots.push_back(slab->index_bytes);
        }
    }
    append_ratio2_roots(session, roots);
}

bool async_eval_before_engram(const Config& cfg, const EngramBatchInput* engram_inputs, int next_layer) {
    return engram_inputs != nullptr &&
           static_cast<bool>(engram_inputs->provider) &&
           cfg.has_engram(next_layer) &&
           engram_inputs->by_layer.find(next_layer) == engram_inputs->by_layer.end();
}

std::shared_ptr<ConeCohort> start_cone(const Config& cfg, const std::vector<Session*>& sessions,
                                       bool nax_sparse_prefill, bool shard_prefill,
                                       bool prefill_int8 = false) {
    static std::atomic<uint64_t> next_id{1};
    auto cohort = std::make_shared<ConeCohort>(next_id.fetch_add(1, std::memory_order_relaxed),
                                                sessions.size(), nax_sparse_prefill, shard_prefill, prefill_int8);
    const int mid = cfg.candidate_source_layer;
    for (size_t i = 0; i < sessions.size(); ++i) {
        auto& lane = cohort->lanes[i];
        lane.decoder.config = cfg;
        lane.decoder.swa_rings.resize(cfg.num_layers);
        lane.decoder.global_pools.resize(cfg.kv_sources.size());
        lane.midpoint = ConeMidpointBuffer(cfg.cone_rows + cfg.prefill_chunk_rows, cfg.hc_mult, cfg.hidden_size);
    }
    for (size_t i = 0; i < sessions.size(); ++i) {
        auto& session = *sessions[i];
        auto& decoder = cohort->lanes[i].decoder;
        std::move(session.swa_rings.begin() + mid, session.swa_rings.end(), decoder.swa_rings.begin() + mid);
        decoder.dspark_rings = std::move(session.dspark_rings);
        session.cone.active = cohort;
        session.cone.lane = i;
    }
    return cohort;
}

void adopt_cone(Session& session) {
    auto& decoder = session.cone.active->lanes[session.cone.lane].decoder;
    const int mid = session.config.candidate_source_layer;
    std::move(decoder.swa_rings.begin() + mid, decoder.swa_rings.end(), session.swa_rings.begin() + mid);
    session.dspark_rings = std::move(decoder.dspark_rings);
    session.cone.active.reset();
}

// Attention at every layer expands its input dependency by window_size - 1.
// SWA writes and DSpark taps consume their layer input.
int cone_input_rows(const Config& cfg, int layer) {
    const int halo = cfg.window_size - 1;
    const int swa_rows = cfg.window_size + (cfg.num_layers - 1 - layer) * halo;
    const int last_tap = cfg.has_dspark() ? cfg.dspark_target_layer_ids.back() : -1;
    return last_tap < layer ? swa_rows
                            : std::max(swa_rows, cfg.dspark_ring_size + (last_tap - layer) * halo);
}

std::optional<size_t> expired_cone_chunks(const Config& cfg, const ConeCohort& cohort,
                                         const std::vector<int>& heads) {
    const int keep_rows = std::max(cfg.cone_rows, cone_input_rows(cfg, cfg.candidate_source_layer));
    size_t expired = 0;
    for (const auto& chunk : cohort.chunks) {
        bool all_expired = true;
        for (size_t i = 0; i < heads.size(); ++i) {
            all_expired &= chunk[i].end <= heads[i] - keep_rows;
        }
        if (!all_expired) break;
        ++expired;
    }
    if (expired < cohort.chunks.size()) {
        for (size_t i = 0; i < heads.size(); ++i) {
            if (heads[i] - cohort.chunks[expired][i].start > cohort.lanes[i].midpoint.capacity) {
                // A stalled lane still needs an earlier shared grid.
                return std::nullopt;
            }
        }
    }
    return expired;
}

// Set VESPERFORGE_DSV41_COHORT_TAIL_BATCH=0 to disable batched cohort DSpark KV
// injection and tail final_readout in replay_cone_decoder and forward_prefill_cohort.
bool cohort_tail_batch_enabled() {
    const char* env = std::getenv("VESPERFORGE_DSV41_COHORT_TAIL_BATCH");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

bool dspark_projections_all_trellis(const Weights& weights, const std::string& prefix,
                                    const Config& cfg) {
    const std::string p0 = dspark_key(prefix, "mtp.0");
    if (!weights.trellis_linear(p0 + ".main_proj")) return false;
    for (int s = 0; s < cfg.dspark_num_stages; ++s) {
        const std::string ap = dspark_key(prefix, "mtp." + std::to_string(s) + ".attn");
        if (!weights.trellis_linear(ap + ".wkv")) return false;
    }
    return true;
}

void inject_dspark_prefill_lanes(const Model& model,
                                 std::vector<Session*>& sessions,
                                 const std::vector<std::vector<Array>>& lane_taps,
                                 const std::vector<int>& keep_starts) {
    const Config& cfg = model.config;
    std::vector<size_t> active;
    active.reserve(sessions.size());
    bool all_single_row = true;
    for (size_t i = 0; i < sessions.size(); ++i) {
        if (lane_taps[i].empty() || lane_taps[i][0].shape(0) <= 0) continue;
        active.push_back(i);
        if (lane_taps[i][0].shape(0) != 1) all_single_row = false;
    }
    if (active.empty()) return;

    const bool all_trellis = dspark_projections_all_trellis(model.weights, model.prefix, cfg);
    if (!cohort_tail_batch_enabled() || active.size() == 1 || (!all_trellis && !all_single_row)) {
        for (size_t i : active) {
            inject_dspark_context_kv(model.weights, model.prefix, cfg, *sessions[i],
                                     lane_taps[i], keep_starts[i], false);
        }
        return;
    }

    // Cap per-dispatch rows at 512 so batched Trellis main_proj stays at <= 0 B delta peak.
    constexpr int kMaxDsparkCohortRows = 512;
    const size_t num_taps = lane_taps[active[0]].size();
    const bool exact_lanes = !all_trellis;
    size_t pos = 0;
    while (pos < active.size()) {
        std::vector<Session*> group_sessions;
        std::vector<int> group_starts;
        std::vector<int> group_lengths;
        std::vector<size_t> group_indices;
        int group_rows = 0;
        while (pos < active.size()) {
            const size_t idx = active[pos];
            const int rows = lane_taps[idx][0].shape(0);
            if (!group_indices.empty() && group_rows + rows > kMaxDsparkCohortRows) break;
            group_indices.push_back(idx);
            group_sessions.push_back(sessions[idx]);
            group_starts.push_back(keep_starts[idx]);
            group_lengths.push_back(rows);
            group_rows += rows;
            ++pos;
        }
        if (group_indices.size() == 1) {
            const size_t idx = group_indices[0];
            inject_dspark_context_kv(model.weights, model.prefix, cfg, *sessions[idx],
                                     lane_taps[idx], keep_starts[idx], false);
            continue;
        }
        std::vector<Array> cohort_taps;
        cohort_taps.reserve(num_taps);
        for (size_t t = 0; t < num_taps; ++t) {
            std::vector<Array> parts;
            parts.reserve(group_indices.size());
            for (size_t idx : group_indices) parts.push_back(lane_taps[idx][t]);
            cohort_taps.push_back(mx::concatenate(std::move(parts), 0));
        }
        inject_dspark_context_kv_cohort(model.weights, model.prefix, cfg, group_sessions,
                                        cohort_taps, group_starts, group_lengths, exact_lanes);
    }
}

void emit_single_row_readouts(const Model& model,
                              const std::vector<Array>& hs,
                              const std::vector<Array>& pres,
                              const std::vector<size_t>& targets,
                              std::vector<Array>& out_logits,
                              std::vector<Array>* roots) {
    if (targets.empty()) return;
    if (targets.size() == 1 || !cohort_tail_batch_enabled()) {
        for (size_t k = 0; k < targets.size(); ++k) {
            out_logits[targets[k]] = final_readout(model, hs[k], pres[k], false);
            if (roots) roots->push_back(out_logits[targets[k]]);
        }
        return;
    }
    ++cohort_tail_readout_batch_calls;
    auto batch_h = mx::concatenate(hs, 0);
    auto batch_pre = mx::concatenate(pres, 0);
    auto batch_logits = final_readout(model, batch_h, batch_pre, true);
    const int vocab = batch_logits.shape(1);
    for (size_t k = 0; k < targets.size(); ++k) {
        const int row = static_cast<int>(k);
        out_logits[targets[k]] = mx::slice(batch_logits, {row, 0}, {row + 1, vocab});
        if (roots) roots->push_back(out_logits[targets[k]]);
    }
}

void replay_cone_decoder(const Model& model, ConeCohort& cohort,
                         const std::vector<PrefillSegment>* segments = nullptr,
                         std::vector<Array>* out_logits = nullptr,
                         std::span<const size_t> caller_by_lane = {}) {
    if (cohort.chunks.empty()) return;
    const Config& cfg = model.config;
    const int mid = cfg.candidate_source_layer;
    const size_t width = cohort.lanes.size();
    // VESPERFORGE_DSV41_FULL_CONE_REPLAY=1 keeps the original grids for comparison.
    const char* full_replay = std::getenv("VESPERFORGE_DSV41_FULL_CONE_REPLAY");
    const bool slice_replay = !full_replay || std::string_view(full_replay) != "1";
    const bool rank_tiles = cohort.shard_prefill && indexer_nax_wide_prefill() &&
        indexer_nax_route(mx::bfloat16, cfg.index_n_heads, cfg.index_head_dim, cfg.index_k_group_size);
    const int qmm_rows = (std::max(16, 4 * cfg.moe_experts) + cfg.moe_topk - 1) / cfg.moe_topk;
    const int min_rows = std::max({65, qmm_rows, cfg.swa_ring_size - cfg.window_size + 1});
    std::vector<Session*> sessions;
    std::vector<std::vector<int>> swa_valid_starts(cfg.num_layers - mid, std::vector<int>(width));
    for (auto& lane : cohort.lanes) sessions.push_back(&lane.decoder);

    std::vector<int> final_ends(width, 0);
    for (size_t i = 0; i < width; ++i) {
        final_ends[i] = cohort.chunks.back()[i].end;
    }

    for (const auto& chunk : cohort.chunks) {
        int distance_to_end = final_ends.front() - chunk.front().end;
        for (size_t i = 1; i < width; ++i) {
            distance_to_end = std::min(distance_to_end, final_ends[i] - chunk[i].end);
        }
        int layer_end = cfg.num_layers;
        while (layer_end > mid && distance_to_end >= cone_input_rows(cfg, layer_end - 1)) --layer_end;
        if (layer_end == mid) continue;

        std::vector<std::vector<int>> replay_starts(layer_end - mid, std::vector<int>(width));
        for (int l = layer_end - 1; l >= mid; --l) {
            // Preserve the rollback slots when slicing an existing replay grid.
            const int rollback_rows = cfg.swa_ring_size + (cfg.num_layers - 1 - l) * (cfg.window_size - 1);
            const int required = std::max(cone_input_rows(cfg, l), rollback_rows);
            const int tile = rank_tiles && cfg.compress_ratio(l) > 0 && cfg.is_index_source(l)
                ? indexer_rank_tile_rows : 64;
            for (size_t i = 0; i < width; ++i) {
                const auto& rows = chunk[i];
                const int cutoff = std::min(final_ends[i] - required, rows.end - min_rows);
                const int excess = slice_replay ? std::max(0, cutoff - rows.start) : 0;
                int start = rows.start + excess / tile * tile;
                // A wider Indexer tile in the next layer can start earlier.
                // Keep that prefix in the preceding layer too.
                if (l + 1 < layer_end) start = std::min(start, replay_starts[l + 1 - mid][i]);
                replay_starts[l - mid][i] = start;
            }
        }
        std::vector<const Array*> mid_h_rings, mid_pre_rings;
        std::vector<int> mid_s0s, mid_caps;
        mid_h_rings.reserve(width);
        mid_pre_rings.reserve(width);
        mid_s0s.reserve(width);
        mid_caps.reserve(width);
        std::vector<int> starts, lengths, original_lengths;
        std::vector<std::vector<uint8_t>> row_kinds(width);
        std::vector<const std::vector<uint8_t>*> masks(width, nullptr);
        std::vector<LaneSharedAttn> shared(width);
        const bool chunk_all_non_bos =
            model.has_bos_sink_guard &&
            std::all_of(chunk.begin(), chunk.end(), [](const auto& r) { return r.all_non_bos; });
        bool need_dspark_taps = false;
        for (size_t i = 0; i < width; ++i) {
            const auto& rows = chunk[i];
            const int start = replay_starts.front()[i];
            const int len = rows.end - start;
            starts.push_back(start);
            lengths.push_back(len);
            if (slice_replay) original_lengths.push_back(rows.end - rows.start);
            const auto& mid_buf = cohort.lanes[i].midpoint;
            mid_h_rings.push_back(&*mid_buf.h_bf16);
            mid_pre_rings.push_back(&*mid_buf.pre_mix_f32);
            mid_s0s.push_back(start % mid_buf.capacity);
            mid_caps.push_back(mid_buf.capacity);
            if (!chunk_all_non_bos && rows.has_row_kinds) {
                row_kinds[i].resize(static_cast<size_t>(len));
                for (int r = 0; r < len; ++r) {
                    row_kinds[i][static_cast<size_t>(r)] =
                        mid_buf.image_mask[static_cast<size_t>((start + r) % mid_buf.capacity)];
                }
                masks[i] = &row_kinds[i];
            }
            if (cfg.has_dspark() && rows.end > final_ends[i] - cfg.dspark_ring_size) {
                need_dspark_taps = true;
            }
        }

        if (active_profile) {
            active_profile->totals.cone_replay_rows +=
                std::accumulate(lengths.begin(), lengths.end(), uint64_t{0});
        }
        auto [h, pre_mix] = cone_gather_midpoint_lanes_gpu(
            mid_h_rings, mid_pre_rings, mid_s0s, lengths, mid_caps, cfg.hc_mult, cfg.hidden_size);

        const auto append_rings = [&](std::vector<Array>& roots) {
            for (const auto* session : sessions) {
                for (int l = mid; l < cfg.num_layers; ++l) roots.push_back(session->swa_rings[l].ring_array());
                for (const auto& ring : session->dspark_rings) roots.push_back(ring.ring_array());
            }
        };
        std::vector<std::vector<Array>> lane_taps(need_dspark_taps ? width : 0);
        const rope::LayerInvFreqs rope_freqs(cfg);
        std::optional<FfnPostInput> pending_ffn_post;
        for (int l = mid; l < layer_end; ++l) {
            const auto& next_starts = replay_starts[l - mid];
            if (next_starts != starts) {
                if (pending_ffn_post) {
                    h = hc_post(pending_ffn_post->ffn_out, pending_ffn_post->residual,
                                pending_ffn_post->post, pending_ffn_post->comb);
                    pending_ffn_post.reset();
                }
                std::vector<int> span_starts(width, 0);
                int offset = 0;
                for (size_t i = 0; i < width; ++i) {
                    const int end = offset + lengths[i];
                    const int start = next_starts[i];
                    const int skip = start - starts[i];
                    if (skip && masks[i]) {
                        row_kinds[i].erase(row_kinds[i].begin(), row_kinds[i].begin() + skip);
                    }
                    if (skip) {
                        for (auto* rows : {&shared[i].topk_idxs, &shared[i].cand_mask, &shared[i].cand_blocks}) {
                            if (auto& rows_array = *rows; rows_array) {
                                rows_array = mx::slice(*rows_array, {skip, 0}, {lengths[i], rows_array->shape(1)});
                            }
                        }
                    }
                    span_starts[i] = offset + skip;
                    starts[i] = start;
                    lengths[i] -= skip;
                    offset = end;
                }
                std::tie(h, pre_mix) = cone_compact_spans_gpu(h, pre_mix, span_starts, lengths);
            }
            if (active_profile) {
                active_profile->totals.cone_replay_layer_rows +=
                    std::accumulate(lengths.begin(), lengths.end(), uint64_t{0});
            }
            auto& valid = swa_valid_starts[l - mid];
            for (size_t i = 0; i < width; ++i) {
                if (sessions[i]->swa_rings[l].length() != starts[i]) valid[i] = starts[i];
                shared[i].swa_valid_start = valid[i];
            }
            Array tap(0.0f);
            Array* tap_ptr = need_dspark_taps && cfg.dspark_tap_index(l) >= 0 ? &tap : nullptr;
            const bool can_defer_next =
                l + 1 < layer_end && replay_starts[l + 1 - mid] == starts &&
                !(need_dspark_taps && cfg.dspark_tap_index(l + 1) >= 0);
            std::optional<FfnPostInput> next_ffn_post;
            FfnPostInput deferred_slot{Array(0.0f), Array(0.0f), Array(0.0f), Array(0.0f)};
            auto [h_next, pre_next] = run_layer_cohort(model, l, rope_freqs.for_ratio(cfg.compress_ratio(l)),
                                                       h, pre_mix, sessions, starts, lengths,
                                                       masks, shared, nullptr, false, l == mid,
                                                       0, false, {}, false, tap_ptr,
                                                       cohort.nax_sparse_prefill, cohort.shard_prefill,
                                                       nullptr, nullptr,
                                                       chunk_all_non_bos, original_lengths,
                                                       false, cohort.prefill_int8,
                                                       pending_ffn_post ? &*pending_ffn_post : nullptr,
                                                       can_defer_next ? &deferred_slot : nullptr);
            pending_ffn_post.reset();
            if (can_defer_next && deferred_slot.residual.ndim() == 3) {
                next_ffn_post.emplace(std::move(deferred_slot));
            }
            if (tap_ptr) {
                int offset = 0;
                for (size_t i = 0; i < width; ++i) {
                    const int first = std::max(starts[i], final_ends[i] - cfg.dspark_ring_size);
                    const int end = offset + lengths[i];
                    const int begin = offset + first - starts[i];
                    if (begin < end) {
                        lane_taps[i].push_back(begin == 0 && end == tap.shape(0)
                            ? tap : mx::slice(tap, {begin, 0}, {end, cfg.hidden_size}));
                    }
                    offset = end;
                }
            }
            h = std::move(h_next);
            pre_mix = std::move(pre_next);
            pending_ffn_post = std::move(next_ffn_post);
            if (((l + 1 - mid) % 8) == 0 && l + 1 < layer_end) {
                std::vector<Array> roots{pre_mix};
                if (pending_ffn_post) {
                    roots.push_back(pending_ffn_post->ffn_out);
                    roots.push_back(pending_ffn_post->residual);
                    roots.push_back(pending_ffn_post->post);
                    roots.push_back(pending_ffn_post->comb);
                } else {
                    roots.push_back(h);
                }
                append_rings(roots);
                vf::async_eval(std::move(roots));
            }
        }
        if (need_dspark_taps) {
            std::vector<int> keep_starts(width, 0);
            for (size_t i = 0; i < width; ++i) {
                keep_starts[i] = std::max(chunk[i].start, final_ends[i] - cfg.dspark_ring_size);
            }
            inject_dspark_prefill_lanes(model, sessions, lane_taps, keep_starts);
        }

        std::vector<Array> roots;
        if (segments && &chunk == &cohort.chunks.back()) {
            std::vector<Array> emit_h, emit_pre;
            std::vector<size_t> emit_callers;
            int end = 0;
            for (size_t i = 0; i < width; ++i) {
                end += lengths[i];
                const size_t caller = caller_by_lane.empty() ? i : caller_by_lane[i];
                if (!(*segments)[caller].emit_logits) continue;
                emit_h.push_back(mx::slice(h, {end - 1, 0, 0}, {end, cfg.hc_mult, cfg.hidden_size}));
                emit_pre.push_back(mx::slice(pre_mix, {end - 1, 0}, {end, cfg.hc_mult}));
                emit_callers.push_back(caller);
            }
            emit_single_row_readouts(model, emit_h, emit_pre, emit_callers, *out_logits, &roots);
        }
        append_rings(roots);
        mx::eval(std::move(roots));
    }
    cohort.chunks.clear();
    for (auto& lane : cohort.lanes) {
        lane.midpoint = {};
        lane.decoder.global_pools.clear();
    }
}

}  // namespace

uint64_t cone_cohort_id(const Session& session) {
    return session.cone.active ? session.cone.active->id : 0;
}

bool cone_midpoint_resident(const Session& session) {
    return session.cone.active &&
        session.cone.active->lanes[session.cone.lane].midpoint.h_bf16.has_value();
}

void flush_cone_tail(const Model& model, Session& session, vf::precision::Plan plan) {
    vf::precision::check(plan);
    session.check_not_paused();
    if (session.cone.active) {
        std::optional<ProfileScope> profile;
        if (session.prefill_profile) profile.emplace(session.prefill_profile, true);
        replay_cone_decoder(model, *session.cone.active);
        adopt_cone(session);
    }
}

std::pair<Array, Array> forward_prefill_layer(const Model& model,
                                              int layer,
                                              const Array& h,
                                              const Array& pre_mix,
                                              Session& session,
                                              LaneSharedAttn& shared,
                                              const EngramBatchInput* engram_inputs,
                                              vf::precision::Plan plan,
                                              HessianTap* tap) {
    vf::precision::check(plan);
    session.check_not_paused();
    if (layer < 0 || layer >= model.config.num_layers) {
        throw std::out_of_range("DeepSeek prefill layer out of range");
    }
    // The arguments forward_prefill_cohort gives each layer of a one-lane prefill without DS_CONE.
    std::vector<Session*> sessions{&session};
    std::vector<int> starts{session.cursor};
    std::vector<int> lengths{h.shape(0)};
    std::vector<const std::vector<uint8_t>*> masks{nullptr};
    std::vector<LaneSharedAttn> shared_attns{std::move(shared)};
    const auto inv_freqs = rope::layer_inv_freqs_gpu(model.config, layer);
    auto out = run_layer_cohort(model, layer, inv_freqs, h, pre_mix, sessions, starts, lengths, masks, shared_attns,
                                engram_inputs, false, false, 0, false, {}, false, nullptr,
                                (plan & vf::precision::c_ds41_prefill) != 0, !stock_indexer_control(),
                                tap, nullptr, false, {}, false, prefill_int8_enabled(plan));
    shared = std::move(shared_attns[0]);
    return out;
}

Array forward_readout(const Model& model, const Array& h, const Array& pre_mix) {
    return final_readout(model, h, pre_mix, false);
}

Array embed_tokens(const Model& model, std::span<const int32_t> tokens) {
    const int n = static_cast<int>(tokens.size());
    auto tok_buf = mx::allocator::malloc(tokens.size() * sizeof(int32_t));
    std::memcpy(tok_buf.buffer().raw_ptr(), tokens.data(), tokens.size() * sizeof(int32_t));
    Array tok_arr(std::move(tok_buf), {n}, mx::int32);
    auto emb = model.weights.embedding(tok_arr, model.key("embed"));
    if (emb.dtype() != mx::bfloat16) {
        emb = mx::astype(emb, mx::bfloat16);
    }
    return emb;
}

Array forward_prefill_multimodal(const Model& model,
                                 Session& session,
                                 std::span<const int32_t> tokens,
                                 const Array& embeddings,
                                 const std::vector<uint8_t>* image_mask,
                                 const EngramBatchInput* engram_inputs,
                                 vf::precision::Plan plan,
                                 bool emit_logits) {
    vf::precision::check(plan);
    if (plan != vf::precision::exact) {
        throw std::invalid_argument("DeepSeek multimodal prefill requires exact precision plan");
    }
    const Config& cfg = model.config;
    const int len = static_cast<int>(tokens.size());
    if (len <= 0 || embeddings.ndim() != 2 || embeddings.shape(0) != len ||
        embeddings.shape(1) != cfg.hidden_size) {
        throw std::invalid_argument("DeepSeek multimodal prefill embeddings shape mismatch");
    }
    if (image_mask != nullptr && !image_mask->empty() &&
        static_cast<int>(image_mask->size()) != len) {
        throw std::invalid_argument("DeepSeek multimodal image mask length mismatch");
    }
    session.check_capacity(len);
    if (session.cone.active) {
        flush_cone_tail(model, session, plan);
    }

    std::optional<ProfileScope> profile;
    const std::array profile_lanes{&session};
    begin_profile(profile, profile_lanes, cfg, true);
    const bool had_turn = session.active_turn.has_value();
    const uint64_t mark = had_turn ? session.save_step_mark() : session.save_turn_mark();
    try {
        session.mark_multimodal();
        Array emb = embeddings.dtype() == mx::bfloat16
            ? embeddings
            : mx::astype(embeddings, mx::bfloat16);
        auto h = mx::broadcast_to(mx::expand_dims(emb, 1), {len, cfg.hc_mult, cfg.hidden_size});
        auto pre_mix = make_identity_pre_mix(len, cfg.hc_mult);

        std::vector<Session*> sessions{&session};
        std::vector<int> start_positions{session.cursor};
        std::vector<int> lane_lengths{len};
        std::vector<const std::vector<uint8_t>*> lane_image_masks{
            (image_mask != nullptr && !image_mask->empty()) ? image_mask : nullptr};
        const std::array<std::span<const int32_t>, 1> lane_tokens{tokens};
        const auto route_masks = build_cohort_route_masks(model, sessions, lane_tokens, lane_image_masks);
        std::vector<LaneSharedAttn> shared_attns(1);
        std::vector<size_t> caller_by_lane;
        const bool shard_prefill = !stock_indexer_control();

        const rope::LayerInvFreqs rope_freqs(cfg);
        std::optional<FfnPostInput> pending_ffn_post;
        for (int l = 0; l < cfg.num_layers; ++l) {
            const bool can_defer_next =
                l + 1 < cfg.num_layers && !(cfg.has_engram(l + 1) && engram_inputs != nullptr);
            FfnPostInput deferred_slot{Array(0.0f), Array(0.0f), Array(0.0f), Array(0.0f)};
            auto [h_next, pre_next] = run_layer_cohort(
                model, l, rope_freqs.for_ratio(cfg.compress_ratio(l)), h, pre_mix, sessions,
                start_positions, lane_lengths, route_masks.lane_masks, shared_attns,
                engram_inputs, false, false, 0, false,
                caller_by_lane, false, nullptr, false, shard_prefill, nullptr, nullptr,
                route_masks.all_non_bos, {}, false, false,
                pending_ffn_post ? &*pending_ffn_post : nullptr,
                can_defer_next ? &deferred_slot : nullptr);
            pending_ffn_post.reset();
            if (can_defer_next && deferred_slot.residual.ndim() == 3) {
                pending_ffn_post.emplace(std::move(deferred_slot));
            }
            h = std::move(h_next);
            pre_mix = std::move(pre_next);
            if (l + 1 < cfg.num_layers &&
                (async_eval_before_engram(cfg, engram_inputs, l + 1) || ((l + 1) % 8) == 0)) {
                std::vector<Array> step_roots{pre_mix};
                if (pending_ffn_post) {
                    step_roots.push_back(pending_ffn_post->ffn_out);
                    step_roots.push_back(pending_ffn_post->residual);
                    step_roots.push_back(pending_ffn_post->post);
                    step_roots.push_back(pending_ffn_post->comb);
                } else {
                    step_roots.push_back(h);
                }
                append_state_roots(session, step_roots);
                vf::async_eval(std::move(step_roots));
            }
        }

        for (int t = 0; t < len; ++t) {
            const bool img = image_mask != nullptr && !image_mask->empty() &&
                             (*image_mask)[static_cast<size_t>(t)] != 0;
            session.push_engram_history(tokens[static_cast<size_t>(t)], img);
        }
        session.cursor += len;

        Array scores(0.0f);
        if (emit_logits) {
            auto hi = mx::slice(h, {len - 1, 0, 0}, {len, cfg.hc_mult, cfg.hidden_size});
            auto pi = mx::slice(pre_mix, {len - 1, 0}, {len, cfg.hc_mult});
            scores = final_readout(model, hi, pi, false);
            mx::eval(scores);
        } else {
            std::vector<Array> roots;
            append_state_roots(session, roots);
            mx::eval(std::move(roots));
        }

        if (had_turn) {
            session.commit_step(mark);
        } else {
            session.commit_turn(mark);
        }
        if (profile) {
            ++profile->totals.chunk_count;
            profile->totals.prompt_tokens += len;
            profile.reset();
            if (emit_logits) session.prefill_profile.reset();
        }
        return scores;
    } catch (...) {
        if (had_turn) {
            session.rollback_step(mark, 0);
            session.commit_step(mark);
        } else {
            session.rollback_turn(mark);
            session.commit_turn(mark);
        }
        throw;
    }
}

bool forward_prefill_cohort(const Model& model,
                            std::vector<Session*>& caller_sessions,
                            const std::vector<PrefillSegment>& segments,
                            const EngramBatchInput* engram_inputs,
                            vf::precision::Plan plan,
                            bool use_cone,
                            std::vector<Array>& out_logits,
                            PrefillPause* pause) {
    vf::precision::check(plan);
    if (caller_sessions.size() != segments.size() || caller_sessions.size() > MAX_PREFILL_LANES) {
        throw std::invalid_argument("DeepSeek prefill needs matching sessions and segments for up to four lanes");
    }
    const bool resuming = pause && pause->trunk;
    if (resuming) {
        const auto& held = *pause->trunk;
        bool same = held.segments == segments && held.plan == plan && held.use_cone == use_cone;
        for (size_t i = 0; same && i < caller_sessions.size(); ++i) {
            same = caller_sessions[i]->prefill_pause == held.id + i &&
                caller_sessions[i]->bos_sink_guard == held.bos_sink_guards[i];
        }
        if (!same) throw std::invalid_argument("DeepSeek prefill resume needs the arguments of the paused call");
    }
    out_logits.clear();
    out_logits.resize(caller_sessions.size(), Array(0.0f));
    if (caller_sessions.empty()) return true;

    const Config& cfg = model.config;
    const bool nax_sparse_prefill = (plan & vf::precision::c_ds41_prefill) != 0;
    const bool prefill_int8 = prefill_int8_enabled(plan);
    PrefillTrunk trunk;
    if (resuming) {
        trunk = std::move(*pause->trunk);
        pause->trunk.reset();
    } else {
        trunk.shard_prefill = !stock_indexer_control();
    }
    const bool shard_prefill = trunk.shard_prefill;

    int total_n = 0;
    bool any_full_logits = false;
    for (size_t i = 0; i < caller_sessions.size(); ++i) {
        const int len = static_cast<int>(segments[i].tokens.size());
        if (!resuming) caller_sessions[i]->check_capacity(len);
        if (!segments[i].is_image.empty() && static_cast<int>(segments[i].is_image.size()) != len) {
            throw std::invalid_argument("segment is_image mask length mismatch");
        }
        total_n += len;
        any_full_logits = any_full_logits || segments[i].full_logits;
    }
    if (total_n == 0) return true;

    const int mid = cfg.candidate_source_layer;
    for (auto* session : caller_sessions) {
        if (session->cone.active && session->cone.active->chunks.empty()) adopt_cone(*session);
    }
    auto cohort = caller_sessions.front()->cone.active;
    const bool any_flush_cone = std::any_of(segments.begin(), segments.end(), [](const PrefillSegment& segment) {
        return segment.flush_cone;
    });
    const auto count_pinned = [&] {
        size_t lanes = 0;
        for (const auto& entry : model.prefill_cones) {
            if (const auto live = entry.lock(); live && !live->chunks.empty()) lanes += live->lanes.size();
        }
        return lanes;
    };
    size_t pinned = 0;
    std::optional<size_t> expired = 0;
    auto& caller_by_lane = trunk.caller_by_lane;
    if (resuming) {
        pinned = count_pinned();
        // Another cohort can replay this one during the pause to reclaim its midpoints.
        // The chunk then opens a new cohort in the lane order of its trunk.
        if (cohort) {
            std::vector<int> heads(caller_sessions.size());
            for (size_t caller = 0; caller < heads.size(); ++caller) {
                const auto& session = *caller_sessions[caller];
                heads[session.cone.lane] = session.cursor + static_cast<int>(segments[caller].tokens.size());
            }
            expired = expired_cone_chunks(cfg, *cohort, heads);
        }
    } else {
        bool cone_eligible = use_cone && !any_full_logits &&
            mid > 0 && mid < cfg.num_layers && cfg.is_kv_source(mid) && cfg.compress_ratio(mid) == 1 &&
            cfg.cone_rows >= cfg.default_cone_rows() &&
            std::none_of(cfg.kv_sources.begin(), cfg.kv_sources.end(), [mid](int layer) { return layer > mid; }) &&
            std::none_of(cfg.engram_layers.begin(), cfg.engram_layers.end(),
                         [mid](int layer) { return layer >= mid; }) &&
            std::none_of(cfg.dspark_target_layer_ids.begin(), cfg.dspark_target_layer_ids.end(),
                         [mid](int layer) { return layer < mid; });
        const size_t width = caller_sessions.size();
        for (size_t caller = 0; cone_eligible && caller < width; ++caller) {
            const auto& session = *caller_sessions[caller];
            const int len = static_cast<int>(segments[caller].tokens.size());
            cone_eligible = !session.active_turn && !session.active_step && len > 0 && len <= cfg.prefill_chunk_rows;
        }

        bool reuse_cohort = cone_eligible;
        if (reuse_cohort) {
            reuse_cohort = !cohort || (cohort->lanes.size() == width &&
                                       cohort->nax_sparse_prefill == nax_sparse_prefill &&
                                       cohort->shard_prefill == shard_prefill &&
                                       cohort->prefill_int8 == prefill_int8);
            if (cohort) caller_by_lane.resize(width, width);
            std::vector<int> heads(width);
            for (size_t caller = 0; reuse_cohort && caller < width; ++caller) {
                const auto& session = *caller_sessions[caller];
                const int len = static_cast<int>(segments[caller].tokens.size());
                reuse_cohort = session.cone.active == cohort;
                if (reuse_cohort && cohort) {
                    const size_t lane = session.cone.lane;
                    reuse_cohort = lane < width && caller_by_lane[lane] == width;
                    if (reuse_cohort) {
                        caller_by_lane[lane] = caller;
                        heads[lane] = session.cursor + len;
                    }
                }
            }
            if (reuse_cohort && cohort) {
                expired = expired_cone_chunks(cfg, *cohort, heads);
                reuse_cohort = expired.has_value();
            }
        }
        if (!reuse_cohort) {
            caller_by_lane.clear();
            for (auto* session : caller_sessions) flush_cone_tail(model, *session, plan);
            cohort.reset();
            expired = 0;
        }
        // Count after the flush, which can free lanes of this call.
        pinned = count_pinned();
        const bool may_start = pinned + width <= MAX_PREFILL_LANES ||
            std::any_of(segments.begin(), segments.end(), [](const auto& segment) { return segment.replay_others; });
        trunk.cone_enabled = cone_eligible && (cohort != nullptr || (!any_flush_cone && may_start));
        if (std::is_sorted(caller_by_lane.begin(), caller_by_lane.end())) caller_by_lane.clear();
    }
    const bool cone_enabled = trunk.cone_enabled;

    std::optional<ProfileScope> profile;
    begin_profile(profile, caller_sessions, cfg, true);
    if (profile && !resuming) {
        ++profile->totals.chunk_count;
        profile->totals.prompt_tokens += total_n;
    }

    // Normalize a continuing cohort to the lane order of its first chunk.
    const auto caller_index = [&](size_t lane) {
        return caller_by_lane.empty() ? lane : caller_by_lane[lane];
    };
    std::vector<Session*> ordered_sessions;
    for (size_t caller : caller_by_lane) ordered_sessions.push_back(caller_sessions[caller]);
    auto& sessions = caller_by_lane.empty() ? caller_sessions : ordered_sessions;
    std::vector<int> start_positions(sessions.size()), lane_lengths(sessions.size());
    std::vector<const std::vector<uint8_t>*> lane_image_masks(sessions.size());
    std::vector<std::span<const int32_t>> lane_tokens(sessions.size());
    std::vector<int32_t> flat_tokens;
    flat_tokens.reserve(static_cast<size_t>(total_n));
    for (size_t lane = 0; lane < sessions.size(); ++lane) {
        const auto& segment = segments[caller_index(lane)];
        start_positions[lane] = sessions[lane]->cursor;
        lane_lengths[lane] = static_cast<int>(segment.tokens.size());
        lane_image_masks[lane] = segment.is_image.empty() ? nullptr : &segment.is_image;
        lane_tokens[lane] = segment.tokens;
        flat_tokens.insert(flat_tokens.end(), segment.tokens.begin(), segment.tokens.end());
    }
    const auto route_masks = build_cohort_route_masks(model, sessions, lane_tokens, lane_image_masks);

    const rope::LayerInvFreqs rope_freqs(cfg);
    // Returns false when the caller pauses the trunk.
    const auto run_trunk = [&](int layers) {
        auto& h = trunk.h;
        auto& pre_mix = trunk.pre_mix;
        if (!resuming) {
            auto tok_buf = mx::allocator::malloc(flat_tokens.size() * sizeof(int32_t));
            std::memcpy(tok_buf.buffer().raw_ptr(), flat_tokens.data(), flat_tokens.size() * sizeof(int32_t));
            Array tok_arr(std::move(tok_buf), {total_n}, mx::int32);

            auto emb = model.weights.embedding(tok_arr, model.key("embed"));
            if (emb.dtype() != mx::bfloat16) emb = mx::astype(emb, mx::bfloat16);
            h = mx::broadcast_to(mx::expand_dims(emb, 1), {total_n, cfg.hc_mult, cfg.hidden_size});
            pre_mix = make_identity_pre_mix(total_n, cfg.hc_mult);
            trunk.shared_attns.resize(sessions.size());
        }
        std::optional<FfnPostInput> pending_ffn_post;
        for (int l = trunk.next_layer; l < layers; ++l) {
            const int tap_idx = trunk.taps.empty() ? -1 : cfg.dspark_tap_index(l);
            Array* tap_ptr = tap_idx >= 0 ? &trunk.taps[static_cast<size_t>(tap_idx)] : nullptr;
            const bool next_has_tap = !trunk.taps.empty() && cfg.dspark_tap_index(l + 1) >= 0;
            const bool can_defer_next =
                l + 1 < layers && !next_has_tap &&
                !(cfg.has_engram(l + 1) && engram_inputs != nullptr);
            FfnPostInput deferred_slot{Array(0.0f), Array(0.0f), Array(0.0f), Array(0.0f)};
            auto [h_next, pre_next] = run_layer_cohort(model, l, rope_freqs.for_ratio(cfg.compress_ratio(l)),
                                                       h, pre_mix, sessions,
                                                       start_positions, lane_lengths,
                                                       route_masks.lane_masks, trunk.shared_attns,
                                                       engram_inputs, false, false, 0, false,
                                                       caller_by_lane, false, tap_ptr, nax_sparse_prefill, shard_prefill,
                                                       nullptr, nullptr,
                                                       route_masks.all_non_bos, {}, false, prefill_int8,
                                                       pending_ffn_post ? &*pending_ffn_post : nullptr,
                                                       can_defer_next ? &deferred_slot : nullptr);
            pending_ffn_post.reset();
            if (can_defer_next && deferred_slot.residual.ndim() == 3) {
                pending_ffn_post.emplace(std::move(deferred_slot));
            }
            h = std::move(h_next);
            pre_mix = std::move(pre_next);
            if (l + 1 == layers) break;
            // Submit each layer, so that `yield` runs close to the layer the GPU has reached.
            // This also starts the earlier layers before an Engram provider blocks.
            const bool yield = pause && pause->yield && pause->yield(l + 1);
            if (yield && pending_ffn_post) {
                h = hc_post(pending_ffn_post->ffn_out, pending_ffn_post->residual,
                            pending_ffn_post->post, pending_ffn_post->comb);
                pending_ffn_post.reset();
            }
            std::vector<Array> step_roots{pre_mix};
            if (pending_ffn_post) {
                step_roots.push_back(pending_ffn_post->ffn_out);
                step_roots.push_back(pending_ffn_post->residual);
                step_roots.push_back(pending_ffn_post->post);
                step_roots.push_back(pending_ffn_post->comb);
            } else {
                step_roots.push_back(h);
            }
            for (const Session* session : sessions) append_state_roots(*session, step_roots);
            if (yield) {
                // Detach everything the pause holds, so that it keeps no graph inputs alive.
                for (const auto& shared : trunk.shared_attns) {
                    for (const auto* rows : {&shared.topk_idxs, &shared.cand_blocks, &shared.cand_mask}) {
                        if (*rows) step_roots.push_back(**rows);
                    }
                }
                step_roots.insert(step_roots.end(), trunk.taps.begin(), trunk.taps.end());
            }
            vf::async_eval(std::move(step_roots));
            if (yield) {
                trunk.next_layer = l + 1;
                return false;
            }
        }
        trunk.shared_attns.clear();
        for (auto* session : sessions) session->prefill_pause = 0;
        return true;
    };
    const auto pause_trunk = [&] {
        static std::atomic<uint64_t> next_id{1};
        if (!resuming) {
            trunk.id = next_id.fetch_add(caller_sessions.size(), std::memory_order_relaxed);
            trunk.segments = segments;
            trunk.plan = plan;
            trunk.use_cone = use_cone;
            for (const auto* session : caller_sessions) trunk.bos_sink_guards.push_back(session->bos_sink_guard);
        }
        auto held = std::make_shared<PrefillTrunk>(std::move(trunk));
        for (size_t i = 0; i < caller_sessions.size(); ++i) caller_sessions[i]->prefill_pause = held->id + i;
        pause->trunk = std::move(held);
        return false;
    };

    if (!cone_enabled) {
        auto& trunk_taps = trunk.taps;
        if (cfg.has_dspark()) {
            trunk_taps.resize(cfg.dspark_target_layer_ids.size(), Array(0.0f));
        }
        if (!run_trunk(cfg.num_layers)) return pause_trunk();
        auto [h, pre_mix] = std::pair{std::move(trunk.h), std::move(trunk.pre_mix)};
        std::vector<Array> roots;
        std::vector<std::vector<Array>> lane_taps(cfg.has_dspark() ? sessions.size() : 0);
        std::vector<int> dspark_starts(cfg.has_dspark() ? sessions.size() : 0, 0);
        std::vector<Array> emit_h, emit_pre;
        std::vector<size_t> emit_lanes;
        int offset = 0;
        for (size_t i = 0; i < sessions.size(); ++i) {
            const int len = lane_lengths[i];
            if (len <= 0) continue;
            if (cfg.has_dspark()) {
                const int keep = std::min(len, cfg.dspark_ring_size);
                const int src_start = offset + (len - keep);
                lane_taps[i].reserve(trunk_taps.size());
                for (const auto& t : trunk_taps) {
                    lane_taps[i].push_back(
                        (src_start == 0 && keep == total_n)
                            ? t
                            : mx::slice(t, {src_start, 0}, {offset + len, cfg.hidden_size}));
                }
                dspark_starts[i] = start_positions[i] + (len - keep);
            }
            for (int t = 0; t < len; ++t) {
                const bool img = lane_image_masks[i] != nullptr && (*lane_image_masks[i])[static_cast<size_t>(t)] != 0;
                sessions[i]->push_engram_history(segments[i].tokens[static_cast<size_t>(t)], img);
            }
            sessions[i]->cursor += len;

            if (segments[i].emit_logits) {
                if (segments[i].full_logits) {
                    auto hi = mx::slice(h, {offset, 0, 0}, {offset + len, cfg.hc_mult, cfg.hidden_size});
                    auto pi = mx::slice(pre_mix, {offset, 0}, {offset + len, cfg.hc_mult});
                    out_logits[i] = final_readout(model, hi, pi, false);
                } else {
                    emit_h.push_back(mx::slice(h, {offset + len - 1, 0, 0}, {offset + len, cfg.hc_mult, cfg.hidden_size}));
                    emit_pre.push_back(mx::slice(pre_mix, {offset + len - 1, 0}, {offset + len, cfg.hc_mult}));
                    emit_lanes.push_back(i);
                }
            } else {
                append_state_roots(*sessions[i], roots);
            }
            offset += len;
        }
        if (cfg.has_dspark()) {
            inject_dspark_prefill_lanes(model, sessions, lane_taps, dspark_starts);
            for (size_t i = 0; i < sessions.size(); ++i) {
                if (lane_lengths[i] <= 0) continue;
                for (const auto& ring : sessions[i]->dspark_rings) {
                    roots.push_back(ring.ring_array());
                }
            }
        }
        emit_single_row_readouts(model, emit_h, emit_pre, emit_lanes, out_logits, nullptr);
        mx::eval(roots);
        finish_prefill_profile(profile, caller_sessions, segments);
        return true;
    }

    {
        if (!run_trunk(mid)) return pause_trunk();
        auto [h, pre_mix] = std::pair{std::move(trunk.h), std::move(trunk.pre_mix)};
        if (!cohort) {
            // Reclaim deferred midpoint buffers before reserving rows for a new cohort.
            // Replayed lanes adopt their materialized state on their next call.
            for (auto& entry : model.prefill_cones) {
                if (pinned + sessions.size() <= MAX_PREFILL_LANES) break;
                if (const auto live = entry.lock(); live && !live->chunks.empty()) {
                    replay_cone_decoder(model, *live);
                    pinned -= live->lanes.size();
                    entry.reset();
                }
            }
            auto free = std::find_if(model.prefill_cones.begin(), model.prefill_cones.end(), [](const auto& entry) {
                const auto live = entry.lock();
                return !live || live->chunks.empty();
            });
            cohort = start_cone(cfg, sessions, nax_sparse_prefill, shard_prefill, prefill_int8);
            *free = cohort;
        }
        for (size_t dropped = 0; dropped < *expired; ++dropped) {
            const auto& chunk = cohort->chunks.front();
            for (size_t i = 0; i < sessions.size(); ++i) {
                ++sessions[i]->cone.evicted_chunks;
                sessions[i]->cone.skipped_upper_rows += chunk[i].end - chunk[i].start;
            }
            cohort->chunks.pop_front();
        }

        const std::string lp = model.layer_key(mid);
        auto x_norm = hc_pre_norm(h, pre_mix, model.weights.get(lp + ".attn_norm.weight"), cfg.norm_eps);
        const int owner = cfg.kv_source_index(mid);
        {
            ProfileTimer decoder(profile ? &profile->totals.decoder_ms : nullptr);
            append_owner_projection_cohort(x_norm, start_positions, lane_lengths, mid, sessions,
                                           model.weights, lp + ".attn", false,
                                           rope_freqs.for_ratio(cfg.compress_ratio(mid)));
        }
        std::vector<ConeCohort::LaneChunk> chunk;
        std::vector<Array> roots;
        int offset = 0;
        for (size_t i = 0; i < sessions.size(); ++i) {
            auto& session = *sessions[i];
            auto& replay = cohort->lanes[i];
            const int start = start_positions[i];
            const int len = lane_lengths[i];
            const int end = offset + len;
            const auto* image_mask = lane_image_masks[i];
            const auto* route_mask = route_masks.lane_masks[i];
            auto lane_h = sessions.size() == 1 ? h
                : mx::slice(h, {offset, 0, 0}, {end, cfg.hc_mult, cfg.hidden_size});
            auto lane_pre = sessions.size() == 1 ? pre_mix
                : mx::slice(pre_mix, {offset, 0}, {end, cfg.hc_mult});
            replay.midpoint.push_rows_gpu(start, lane_h, lane_pre, route_mask,
                                          route_masks.all_non_bos ? kRouteRowNonBos : kRouteRowDefault);
            replay.decoder.global_pools[owner] = session.global_pools[owner];

            for (int t = 0; t < len; ++t) {
                const bool image = image_mask && (*image_mask)[static_cast<size_t>(t)] != 0;
                session.push_engram_history(segments[caller_index(i)].tokens[static_cast<size_t>(t)], image);
            }
            session.cursor += len;
            const bool lane_all_non_bos = route_masks.all_non_bos ||
                (route_mask != nullptr && !route_mask->empty() &&
                 std::all_of(route_mask->begin(), route_mask->end(),
                             [](uint8_t k) { return k == kRouteRowNonBos; }));
            chunk.push_back({start, session.cursor, route_masks.all_non_bos || route_mask != nullptr, lane_all_non_bos});
            roots.push_back(*replay.midpoint.h_bf16);
            roots.push_back(*replay.midpoint.pre_mix_f32);
            append_state_roots(session, roots);
            offset = end;
        }
        cohort->chunks.push_back(std::move(chunk));
        mx::eval(std::move(roots));
    }
    if (any_flush_cone) {
        replay_cone_decoder(model, *cohort, &segments, &out_logits, caller_by_lane);
        for (auto* session : sessions) adopt_cone(*session);
    }
    finish_prefill_profile(profile, caller_sessions, segments);
    return true;
}

void forward_decode_batch(const Model& model,
                          std::vector<Session*>& sessions,
                          const std::vector<int32_t>& tokens,
                          const std::vector<uint8_t>* is_image,
                          const EngramBatchInput* engram_inputs,
                          vf::precision::Plan plan,
                          Array& out_logits,
                          bool maintain_dspark) {
    vf::precision::check(plan);
    if (sessions.size() != tokens.size() || sessions.size() > MAX_DECODE_LANES) {
        throw std::invalid_argument("DeepSeek decode needs matching sessions and tokens for up to 32 lanes");
    }
    const int w = static_cast<int>(sessions.size());
    if (w == 0) {
        out_logits = Array(0.0f);
        return;
    }

    const Config& cfg = model.config;
    // Set VESPERFORGE_DSV41_MQA8_DECODE=0 to compare against the single-head kernel.
    const char* mqa8_env = std::getenv("VESPERFORGE_DSV41_MQA8_DECODE");
    const bool single_row_mqa8 = mqa8_env == nullptr || std::strcmp(mqa8_env, "0") != 0;
    // Set VESPERFORGE_DSV41_SPLIT_ATTN=0 to compare against the one-dispatch-per-lane kernel.
    const char* split_env = std::getenv("VESPERFORGE_DSV41_SPLIT_ATTN");
    const bool split_attn = split_env == nullptr || std::strcmp(split_env, "0") != 0;
    const bool exact_lanes = w > 1;

    std::vector<int> start_positions(static_cast<size_t>(w), 0);
    std::vector<int> lane_lengths(static_cast<size_t>(w), 1);
    std::vector<std::vector<uint8_t>> single_masks(static_cast<size_t>(w));
    std::vector<const std::vector<uint8_t>*> lane_image_masks(static_cast<size_t>(w), nullptr);
    std::vector<std::span<const int32_t>> lane_tokens(static_cast<size_t>(w));

    for (int i = 0; i < w; ++i) {
        if (sessions[static_cast<size_t>(i)]->cone.active) {
            flush_cone_tail(model, *sessions[static_cast<size_t>(i)], plan);
        }
        sessions[static_cast<size_t>(i)]->check_capacity(1);
        start_positions[static_cast<size_t>(i)] = sessions[static_cast<size_t>(i)]->cursor;
        lane_tokens[static_cast<size_t>(i)] = {&tokens[static_cast<size_t>(i)], 1};
        if (is_image != nullptr && i < static_cast<int>(is_image->size())) {
            single_masks[static_cast<size_t>(i)] = {(*is_image)[static_cast<size_t>(i)]};
            lane_image_masks[static_cast<size_t>(i)] = &single_masks[static_cast<size_t>(i)];
        }
    }
    const auto route_masks = build_cohort_route_masks(model, sessions, lane_tokens, lane_image_masks);

    std::optional<ProfileScope> profile;
    begin_profile(profile, sessions, cfg, false);

    auto tok_buf = mx::allocator::malloc(tokens.size() * sizeof(int32_t));
    std::memcpy(tok_buf.buffer().raw_ptr(), tokens.data(), tokens.size() * sizeof(int32_t));
    Array tok_arr(std::move(tok_buf), {w}, mx::int32);

    auto emb = model.weights.embedding(tok_arr, model.key("embed"));
    if (emb.dtype() != mx::bfloat16) {
        emb = mx::astype(emb, mx::bfloat16);
    }
    Array h = mx::broadcast_to(mx::expand_dims(emb, 1), {w, cfg.hc_mult, cfg.hidden_size});
    Array pre_mix = make_identity_pre_mix(w, cfg.hc_mult);

    std::vector<LaneSharedAttn> shared_attns(static_cast<size_t>(w));
    const bool track_dspark = maintain_dspark && cfg.has_dspark();
    std::vector<Array> decode_taps;
    if (track_dspark) {
        decode_taps.resize(cfg.dspark_target_layer_ids.size(), Array(0.0f));
    }
    const rope::LayerInvFreqs rope_freqs(cfg);
    const Array positions(start_positions.data(), {w}, mx::int32);
    if (engram_inputs && engram_inputs->prefetch_decode) engram_inputs->prefetch_decode();
    for (int l = 0; l < cfg.num_layers; ++l) {
        Array* tap_ptr = nullptr;
        if (track_dspark) {
            const int tap_idx = cfg.dspark_tap_index(l);
            if (tap_idx >= 0) {
                tap_ptr = &decode_taps[static_cast<size_t>(tap_idx)];
            }
        }
        auto [h_next, pre_next] = run_layer_cohort(model, l, rope_freqs.for_ratio(cfg.compress_ratio(l)),
                                                   h, pre_mix, sessions,
                                                   start_positions, lane_lengths,
                                                   route_masks.lane_masks, shared_attns,
                                                   engram_inputs, exact_lanes, false, 0, single_row_mqa8,
                                                   {}, split_attn, tap_ptr, false, false, nullptr,
                                                   &positions,
                                                   route_masks.all_non_bos, {});
        h = std::move(h_next);
        pre_mix = std::move(pre_next);
        const bool before_engram = l == 0 && engram_inputs != nullptr &&
                                   static_cast<bool>(engram_inputs->prefetch_decode) && cfg.has_engram(1);
        if (l + 1 < cfg.num_layers && (before_engram || ((l + 1) % 8) == 0)) {
            std::vector<Array> step_roots{h, pre_mix};
            for (const Session* s : sessions) {
                append_state_roots(*s, step_roots);
            }
            vf::async_eval(step_roots);
        }
    }

    // The final layer group has no intermediate evaluation fence.
    std::vector<Array> ratio2_roots;
    for (const auto* session : sessions) append_ratio2_roots(*session, ratio2_roots, true);
    if (!ratio2_roots.empty()) vf::async_eval(std::move(ratio2_roots));

    if (track_dspark) {
        inject_dspark_context_kv_batch(model.weights, model.prefix, cfg, sessions,
                                       decode_taps, start_positions, exact_lanes);
        std::vector<Array> dspark_roots;
        for (int i = 0; i < w; ++i) {
            for (const auto& ring : sessions[static_cast<size_t>(i)]->dspark_rings) {
                dspark_roots.push_back(ring.ring_array());
            }
        }
        profile_eval(ProfilePhase::sync_eval, dspark_roots);
        vf::async_eval(std::move(dspark_roots));
    }

    for (int i = 0; i < w; ++i) {
        const bool img = is_image != nullptr && i < static_cast<int>(is_image->size()) &&
                         (*is_image)[static_cast<size_t>(i)] != 0;
        sessions[static_cast<size_t>(i)]->push_engram_history(tokens[static_cast<size_t>(i)], img);
        sessions[static_cast<size_t>(i)]->cursor += 1;
    }

    out_logits = final_readout(model, h, pre_mix, exact_lanes);
    if (profile) {
        ++profile->totals.steps;
        profile->totals.total_verify_rows += w;
        profile->totals.committed_tokens += w;
    }
}

VerifyStepResult forward_verify_step(const Model& model,
                                     Session& session,
                                     const std::vector<int32_t>& tokens,
                                     const std::vector<uint8_t>* is_image,
                                     const EngramBatchInput* engram_inputs,
                                     vf::precision::Plan plan,
                                     int max_emit,
                                     std::span<const uint32_t> stop_tokens,
                                     Array* out_logits,
                                     bool maintain_dspark,
                                     const sampling::Params* sample,
                                     std::span<const Array> draft_q_probs) {
    vf::precision::check(plan);
    if (tokens.empty() || tokens.size() > MAX_SINGLE_VERIFY_ROWS ||
        tokens.size() > static_cast<size_t>(session.config.swa_ring_size - session.config.window_size)) {
        throw std::invalid_argument("invalid DeepSeek single-lane verify rows");
    }
    if (!draft_q_probs.empty() &&
        (sample == nullptr || draft_q_probs.size() != tokens.size() - 1)) {
        throw std::invalid_argument("DeepSeek rejection verification needs matching draft distributions");
    }
    const int rows = static_cast<int>(tokens.size());
    if (is_image != nullptr && !is_image->empty() && static_cast<int>(is_image->size()) != rows) {
        throw std::invalid_argument("verify step is_image length mismatch");
    }
    if (max_emit < 0) {
        throw std::invalid_argument("verify step max_emit must be non-negative");
    }

    if (session.cone.active) {
        flush_cone_tail(model, session, plan);
    }
    session.check_capacity(rows);

    std::optional<ProfileScope> profile;
    const std::array profile_lanes{&session};
    begin_profile(profile, profile_lanes, model.config, false);
    if (profile) {
        ++profile->totals.steps;
        profile->totals.total_verify_rows += rows;
        profile->totals.draft_tokens += rows - 1;
    }

    std::vector<DsparkRingMark> dspark_marks;
    const uint64_t mark = session.save_step_mark();
    try {
        const Config& cfg = model.config;
        const char* mqa8_env = std::getenv("VESPERFORGE_DSV41_MQA8_DECODE");
        const bool single_row_mqa8 = mqa8_env == nullptr || std::strcmp(mqa8_env, "0") != 0;
        const char* split_env = std::getenv("VESPERFORGE_DSV41_SPLIT_ATTN");
        const bool split_attn = split_env == nullptr || std::strcmp(split_env, "0") != 0;
        const bool exact_lanes = rows > 1;

        const int start_pos = session.cursor;
        std::vector<Session*> sessions{&session};
        std::vector<int> start_positions{start_pos};
        std::vector<int> lane_lengths{rows};
        std::vector<const std::vector<uint8_t>*> lane_image_masks{
            (is_image != nullptr && !is_image->empty()) ? is_image : nullptr};
        const std::array<std::span<const int32_t>, 1> lane_tokens{tokens};
        const auto route_masks = build_cohort_route_masks(model, sessions, lane_tokens, lane_image_masks);

        auto tok_buf = mx::allocator::malloc(tokens.size() * sizeof(int32_t));
        std::memcpy(tok_buf.buffer().raw_ptr(), tokens.data(), tokens.size() * sizeof(int32_t));
        Array tok_arr(std::move(tok_buf), {rows}, mx::int32);

        auto emb = model.weights.embedding(tok_arr, model.key("embed"));
        if (emb.dtype() != mx::bfloat16) {
            emb = mx::astype(emb, mx::bfloat16);
        }
        Array h = mx::broadcast_to(mx::expand_dims(emb, 1), {rows, cfg.hc_mult, cfg.hidden_size});
        Array pre_mix = make_identity_pre_mix(rows, cfg.hc_mult);

        std::vector<LaneSharedAttn> shared_attns(1);
        const bool track_dspark = maintain_dspark && cfg.has_dspark();
        std::vector<Array> verify_taps;
        if (track_dspark) {
            verify_taps.resize(cfg.dspark_target_layer_ids.size(), Array(0.0f));
        }
        const rope::LayerInvFreqs rope_freqs(cfg);
        std::vector<int32_t> row_positions(static_cast<size_t>(rows));
        std::iota(row_positions.begin(), row_positions.end(), start_pos);
        const Array batch_positions(row_positions.data(), {rows}, mx::int32);
        if (engram_inputs && engram_inputs->prefetch_decode) engram_inputs->prefetch_decode();
        for (int l = 0; l < cfg.num_layers; ++l) {
            Array* tap_ptr = nullptr;
            if (track_dspark) {
                const int tap_idx = cfg.dspark_tap_index(l);
                if (tap_idx >= 0) {
                    tap_ptr = &verify_taps[static_cast<size_t>(tap_idx)];
                }
            }
            auto [h_next, pre_next] = run_layer_cohort(model, l, rope_freqs.for_ratio(cfg.compress_ratio(l)),
                                                       h, pre_mix, sessions,
                                                       start_positions, lane_lengths,
                                                       route_masks.lane_masks, shared_attns,
                                                       engram_inputs, exact_lanes, false, 0,
                                                       single_row_mqa8, {}, split_attn, tap_ptr,
                                                       false, false, nullptr, &batch_positions,
                                                       route_masks.all_non_bos, {}, true);
            h = std::move(h_next);
            pre_mix = std::move(pre_next);
            const bool before_engram = l == 0 && engram_inputs != nullptr &&
                                       static_cast<bool>(engram_inputs->prefetch_decode) && cfg.has_engram(1);
            if (l + 1 < cfg.num_layers && (before_engram || ((l + 1) % 8) == 0)) {
                std::vector<Array> step_roots{h, pre_mix};
                append_state_roots(session, step_roots);
                vf::async_eval(std::move(step_roots));
            }
        }

        for (int r = 0; r < rows; ++r) {
            const bool img = is_image != nullptr && !is_image->empty() &&
                             (*is_image)[static_cast<size_t>(r)] != 0;
            session.push_engram_history(tokens[static_cast<size_t>(r)], img);
        }
        session.cursor += rows;

        Array logits = final_readout(model, h, pre_mix, exact_lanes, !out_logits);
        const bool rejection_sampled = sample != nullptr && !draft_q_probs.empty();
        std::vector<Array> eval_roots;
        Array readout(0u);
        std::vector<Array> rej_readouts;
        Array bonus_readout(0u);
        if (rejection_sampled) {
            const int k = rows - 1;
            rej_readouts.reserve(static_cast<size_t>(k));
            for (int r = 0; r < k; ++r) {
                sampling::Params rp = *sample;
                rp.abs_pos += static_cast<uint64_t>(r);
                auto row_logits = mx::slice(logits, {r, 0}, {r + 1, cfg.vocab_size});
                rej_readouts.push_back(sampling::rejection_verify_row0(
                    row_logits, draft_q_probs[static_cast<size_t>(r)],
                    static_cast<uint32_t>(tokens[static_cast<size_t>(r + 1)]), rp, {}, {},
                    sampling::no_extra_seen, static_cast<uint32_t>(r)));
                eval_roots.push_back(rej_readouts.back());
            }
            sampling::Params bp = *sample;
            bp.abs_pos += static_cast<uint64_t>(k);
            auto bonus_logits = mx::slice(logits, {k, 0}, {k + 1, cfg.vocab_size});
            bonus_readout = sampling::sample_readout(bonus_logits, {&bp, 1}, {});
            eval_roots.push_back(bonus_readout);
        } else {
            // Copy proposes a point mass at the draft token. Take the ordinary target
            // draw at each position. Equality accepts with p(draft), and conditional
            // on inequality the draw already has the normalized residual law.
            readout = [&] {
                if (!sample) return vf::verify_readout(logits);
                std::array<sampling::Params, MAX_SINGLE_VERIFY_ROWS> params;
                for (int r = 0; r < rows; ++r) {
                    params[r] = *sample;
                    params[r].abs_pos += r;
                }
                return sampling::sample_readout(logits, {params.data(), tokens.size()}, {});
            }();
            eval_roots.push_back(readout);
        }
        if (out_logits != nullptr) {
            eval_roots.push_back(logits);
        }
        std::optional<Array> captured;
        if (track_dspark) {
            captured = fold_tap_mean_concat3_bf16_gpu(verify_taps);
            eval_roots.push_back(*captured);
        }
        append_state_roots(session, eval_roots);
        {
            ProfileTimer eval(profile ? &profile->totals.phase(ProfilePhase::sync_eval) : nullptr);
            mx::eval(std::move(eval_roots));
        }

        VerifyStepResult result;
        const auto is_stop = [&](uint32_t tok) {
            return std::find(stop_tokens.begin(), stop_tokens.end(), tok) != stop_tokens.end();
        };
        const int emit_limit = max_emit > 0 ? std::min(rows, max_emit) : rows;
        result.emitted.reserve(static_cast<size_t>(emit_limit));
        if (rejection_sampled) {
            const int k = rows - 1;
            const int draft_check = std::min(k, emit_limit);
            bool rejected = false;
            bool stopped = false;
            for (int r = 0; r < draft_check; ++r) {
                const uint32_t* w = rej_readouts[static_cast<size_t>(r)].data<uint32_t>();
                if (!w[0]) {
                    throw vf::NonFiniteTextLogits();
                }
                const uint32_t tok = w[2];
                result.emitted.push_back(tok);
                if (!w[1]) {
                    rejected = true;
                    break;
                }
                ++result.accepted_drafts;
                if (is_stop(tok)) {
                    stopped = true;
                    break;
                }
            }
            if (!rejected && !stopped && result.accepted_drafts == k &&
                static_cast<int>(result.emitted.size()) < emit_limit) {
                const uint32_t* bw = bonus_readout.data<uint32_t>();
                if (!bw[0]) {
                    throw vf::NonFiniteTextLogits();
                }
                result.emitted.push_back(bw[1]);
            }
        } else {
            const uint32_t* selected = readout.data<uint32_t>();
            const auto prediction = [&](int r) { return selected[2 * r + 1]; };
            if (!sample) {
                result.argmax.reserve(tokens.size());
                for (int r = 0; r < rows; ++r) result.argmax.push_back(prediction(r));
            }
            for (int r = 0; r < emit_limit; ++r) {
                if (!selected[2 * r]) {
                    throw vf::NonFiniteTextLogits();
                }
                const uint32_t tok = prediction(r);
                result.emitted.push_back(tok);
                if (r + 1 == rows || tok != static_cast<uint32_t>(tokens[r + 1])) {
                    break;
                }
                ++result.accepted_drafts;
                if (is_stop(tok)) {
                    break;
                }
            }
        }
        result.kept_inputs = static_cast<int>(result.emitted.size());

        const uint8_t* img_ptr = (is_image != nullptr && !is_image->empty()) ? is_image->data() : nullptr;
        session.rollback_step(mark, result.kept_inputs, tokens.data(), img_ptr);

        if (track_dspark) {
            dspark_marks.reserve(session.dspark_rings.size());
            for (const auto& ring : session.dspark_rings) dspark_marks.push_back(ring.capture_cow());
            const int end = result.kept_inputs;
            const int begin = std::max(0, end - cfg.dspark_ring_size);
            const auto kept = begin == 0 && end == rows
                ? *captured : mx::slice(*captured, {begin, 0}, {end, captured->shape(1)});
            inject_dspark_captured(model.weights, model.prefix, cfg, session,
                                   kept, start_pos + begin, exact_lanes);
            std::vector<Array> dspark_roots;
            dspark_roots.reserve(session.dspark_rings.size());
            for (const auto& ring : session.dspark_rings) {
                dspark_roots.push_back(ring.ring_array());
            }
            if (active_profile) {
                profile_eval(ProfilePhase::sync_eval, dspark_roots);
            } else {
                vf::async_eval(std::move(dspark_roots));
            }
        }
        session.commit_step(mark);

        if (out_logits != nullptr) {
            *out_logits = std::move(logits);
        }
        if (profile) {
            profile->totals.committed_tokens += result.emitted.size();
            profile->totals.accepted_tokens += result.accepted_drafts;
        }
        return result;
    } catch (...) {
        for (size_t i = 0; i < dspark_marks.size(); ++i) {
            session.dspark_rings[i].restore_cow(dspark_marks[i]);
        }
        if (session.active_step.has_value() && session.active_step->id == mark) {
            session.rollback_step(mark, 0);
            session.commit_step(mark);
        }
        throw;
    }
}

std::array<CopyBatchStep, MAX_DECODE_LANES> forward_verify_cohort(
    const Model& model,
    std::span<const VerifyCohortLane> lanes,
    const EngramBatchInput* engram_inputs,
    vf::precision::Plan plan,
    Array* out_logits,
    bool maintain_dspark) {
    vf::precision::check(plan);
    if (plan != vf::precision::exact ||
        lanes.size() < 2 || lanes.size() > MAX_DECODE_LANES) {
        throw std::invalid_argument("DeepSeek cohort verification needs 2 to 32 lanes and a supported decode plan");
    }

    std::vector<Session*> sessions;
    std::vector<int> starts;
    std::vector<int> lengths;
    std::vector<std::vector<uint8_t>> image_masks(lanes.size());
    std::vector<const std::vector<uint8_t>*> masks(lanes.size(), nullptr);
    std::array<int32_t, MAX_COHORT_VERIFY_ROWS> tokens{};
    sessions.reserve(lanes.size());
    starts.reserve(lanes.size());
    lengths.reserve(lanes.size());

    int total_rows = 0;
    for (size_t i = 0; i < lanes.size(); ++i) {
        const auto& lane = lanes[i];
        if (lane.session == nullptr || lane.session->active_step ||
            std::find(sessions.begin(), sessions.end(), lane.session) != sessions.end()) {
            throw std::invalid_argument("invalid DeepSeek cohort verify session");
        }
        const int ring_slack = lane.session->config.swa_ring_size - lane.session->config.window_size;
        if (lane.tokens.empty() || lane.tokens.size() > (lanes.size() <= MAX_PREFILL_LANES
                ? MAX_VERIFY_ROWS_PER_LANE : MAX_WIDE_VERIFY_ROWS_PER_LANE) || lane.max_emit <= 0 ||
            static_cast<int>(lane.tokens.size()) > ring_slack ||
            (!lane.is_image.empty() && lane.is_image.size() != lane.tokens.size()) ||
            lane.tokens.size() > static_cast<size_t>(MAX_COHORT_VERIFY_ROWS - total_rows)) {
            throw std::invalid_argument("invalid DeepSeek cohort verify rows");
        }
        if (!lane.draft_q_probs.empty() &&
            (lane.sample == nullptr || lane.draft_q_probs.size() != lane.tokens.size() - 1)) {
            throw std::invalid_argument("DeepSeek cohort rejection verification needs matching draft distributions");
        }
        const int rows = static_cast<int>(lane.tokens.size());
        lane.session->check_capacity(rows);
        sessions.push_back(lane.session);
        starts.push_back(lane.session->cursor);
        lengths.push_back(rows);
        if (!lane.is_image.empty()) {
            image_masks[i].assign(lane.is_image.begin(), lane.is_image.end());
            masks[i] = &image_masks[i];
        }
        std::copy(lane.tokens.begin(), lane.tokens.end(), tokens.begin() + total_rows);
        total_rows += rows;
    }
    for (Session* session : sessions) {
        if (session->cone.active) flush_cone_tail(model, *session, plan);
    }

    std::optional<ProfileScope> profile;
    begin_profile(profile, sessions, model.config, false);
    if (profile) {
        ++profile->totals.steps;
        profile->totals.total_verify_rows += total_rows;
        profile->totals.draft_tokens += total_rows - lanes.size();
    }

    std::array<uint64_t, MAX_DECODE_LANES> marks{};
    std::array<std::vector<DsparkRingMark>, MAX_DECODE_LANES> dspark_marks{};
    size_t marked = 0;
    const auto restore_dspark_marks = [&] {
        for (size_t i = 0; i < lanes.size(); ++i) {
            for (size_t s = 0; s < dspark_marks[i].size() && s < sessions[i]->dspark_rings.size(); ++s) {
                sessions[i]->dspark_rings[s].restore_cow(dspark_marks[i][s]);
            }
            dspark_marks[i].clear();
        }
    };
    const auto discard = [&] {
        restore_dspark_marks();
        for (size_t i = 0; i < marked; ++i) {
            sessions[i]->rollback_step(marks[i], 0);
            sessions[i]->commit_step(marks[i]);
        }
        marked = 0;
    };

    try {
        for (Session* session : sessions) {
            marks[marked] = session->save_step_mark();
            ++marked;
        }

        const auto& cfg = model.config;
        const char* mqa8_env = std::getenv("VESPERFORGE_DSV41_MQA8_DECODE");
        const bool single_row_mqa8 = mqa8_env == nullptr || std::strcmp(mqa8_env, "0") != 0;
        const char* split_env = std::getenv("VESPERFORGE_DSV41_SPLIT_ATTN");
        const bool split_attn = split_env == nullptr || std::strcmp(split_env, "0") != 0;

        auto tok_buf = mx::allocator::malloc(static_cast<size_t>(total_rows) * sizeof(int32_t));
        std::memcpy(tok_buf.buffer().raw_ptr(), tokens.data(), static_cast<size_t>(total_rows) * sizeof(int32_t));
        Array tok_arr(std::move(tok_buf), {total_rows}, mx::int32);
        auto emb = model.weights.embedding(tok_arr, model.key("embed"));
        if (emb.dtype() != mx::bfloat16) emb = mx::astype(emb, mx::bfloat16);
        Array h = mx::broadcast_to(mx::expand_dims(emb, 1), {total_rows, cfg.hc_mult, cfg.hidden_size});
        Array pre_mix = make_identity_pre_mix(total_rows, cfg.hc_mult);

        std::vector<LaneSharedAttn> shared_attns(lanes.size());
        const bool track_dspark = maintain_dspark && cfg.has_dspark();
        std::vector<Array> verify_taps;
        if (track_dspark) {
            verify_taps.resize(cfg.dspark_target_layer_ids.size(), Array(0.0f));
        }
        const rope::LayerInvFreqs rope_freqs(cfg);
        std::vector<int32_t> row_positions;
        row_positions.reserve(static_cast<size_t>(total_rows));
        for (size_t i = 0; i < starts.size(); ++i) {
            for (int r = 0; r < lengths[i]; ++r) {
                row_positions.push_back(starts[i] + r);
            }
        }
        const Array positions(row_positions.data(), mx::Shape{total_rows}, mx::int32);
        std::vector<std::span<const int32_t>> lane_tokens(lanes.size());
        for (size_t i = 0; i < lanes.size(); ++i) {
            lane_tokens[i] = lanes[i].tokens;
        }
        const auto route_masks = build_cohort_route_masks(model, sessions, lane_tokens, masks);
        if (engram_inputs && engram_inputs->prefetch_decode) engram_inputs->prefetch_decode();
        for (int l = 0; l < cfg.num_layers; ++l) {
            Array* tap_ptr = nullptr;
            if (track_dspark) {
                const int tap_idx = cfg.dspark_tap_index(l);
                if (tap_idx >= 0) {
                    tap_ptr = &verify_taps[static_cast<size_t>(tap_idx)];
                }
            }
            auto [h_next, pre_next] = run_layer_cohort(model, l, rope_freqs.for_ratio(cfg.compress_ratio(l)),
                                                       h, pre_mix, sessions, starts, lengths,
                                                       route_masks.lane_masks, shared_attns, engram_inputs, true, false, 0,
                                                       single_row_mqa8, {}, split_attn, tap_ptr,
                                                       false, false, nullptr,
                                                       &positions,
                                                       route_masks.all_non_bos, {});
            h = std::move(h_next);
            pre_mix = std::move(pre_next);
            const bool before_engram = l == 0 && engram_inputs != nullptr &&
                                       static_cast<bool>(engram_inputs->prefetch_decode) && cfg.has_engram(1);
            if (l + 1 < cfg.num_layers && (before_engram || ((l + 1) % 8) == 0)) {
                std::vector<Array> roots{h, pre_mix};
                for (const Session* session : sessions) append_state_roots(*session, roots);
                vf::async_eval(std::move(roots));
            }
        }

        Array logits = final_readout(model, h, pre_mix, true, !out_logits);
        const bool any_sampled = std::any_of(lanes.begin(), lanes.end(),
                                             [](const auto& l) { return l.sample != nullptr; });
        std::vector<Array> roots;
        Array greedy_readout(0u);
        std::vector<std::vector<Array>> lane_rej;
        std::vector<std::optional<Array>> lane_bonus;
        std::vector<std::optional<Array>> lane_direct_readout;
        if (!any_sampled) {
            greedy_readout = vf::verify_readout(logits);
            roots.push_back(greedy_readout);
        } else {
            lane_rej.resize(lanes.size());
            lane_bonus.resize(lanes.size());
            lane_direct_readout.resize(lanes.size());
            int off = 0;
            for (size_t i = 0; i < lanes.size(); ++i) {
                const auto& lane = lanes[i];
                const int rows_i = lengths[i];
                const int k_i = rows_i - 1;
                if (lane.sample != nullptr && !lane.draft_q_probs.empty()) {
                    lane_rej[i].reserve(static_cast<size_t>(k_i));
                    for (int r = 0; r < k_i; ++r) {
                        sampling::Params rp = *lane.sample;
                        rp.abs_pos += static_cast<uint64_t>(r);
                        auto row_logits = mx::slice(logits, {off + r, 0}, {off + r + 1, cfg.vocab_size});
                        lane_rej[i].push_back(sampling::rejection_verify_row0(
                            row_logits, lane.draft_q_probs[static_cast<size_t>(r)],
                            static_cast<uint32_t>(lane.tokens[static_cast<size_t>(r + 1)]), rp, {}, {},
                            sampling::no_extra_seen, static_cast<uint32_t>(r)));
                        roots.push_back(lane_rej[i].back());
                    }
                    sampling::Params bp = *lane.sample;
                    bp.abs_pos += static_cast<uint64_t>(k_i);
                    auto bonus_logits = mx::slice(logits, {off + k_i, 0}, {off + k_i + 1, cfg.vocab_size});
                    lane_bonus[i] = sampling::sample_readout(bonus_logits, {&bp, 1}, {});
                    roots.push_back(*lane_bonus[i]);
                } else {
                    auto lane_logits = mx::slice(logits, {off, 0}, {off + rows_i, cfg.vocab_size});
                    if (lane.sample != nullptr) {
                        std::array<sampling::Params, MAX_VERIFY_ROWS_PER_LANE> params;
                        for (int r = 0; r < rows_i; ++r) {
                            params[static_cast<size_t>(r)] = *lane.sample;
                            params[static_cast<size_t>(r)].abs_pos += static_cast<uint64_t>(r);
                        }
                        lane_direct_readout[i] = sampling::sample_readout(
                            lane_logits, {params.data(), static_cast<size_t>(rows_i)}, {});
                    } else {
                        lane_direct_readout[i] = vf::verify_readout(lane_logits);
                    }
                    roots.push_back(*lane_direct_readout[i]);
                }
                off += rows_i;
            }
        }
        if (out_logits != nullptr) roots.push_back(logits);
        if (track_dspark) {
            for (const auto& t : verify_taps) roots.push_back(t);
        }
        for (const Session* session : sessions) append_state_roots(*session, roots);
        {
            ProfileTimer eval(profile ? &profile->totals.phase(ProfilePhase::sync_eval) : nullptr);
            mx::eval(std::move(roots));
        }
        if (out_logits != nullptr) *out_logits = std::move(logits);

        std::array<CopyBatchStep, MAX_DECODE_LANES> results{};
        bool any_nonfinite = false;
        if (!any_sampled) {
            const uint32_t* row = greedy_readout.data<uint32_t>();
            for (size_t i = 0; i < lanes.size(); ++i) {
                const auto& lane = lanes[i];
                auto& result = results[i];
                result.drafted = static_cast<uint32_t>(lengths[i] - 1);
                while (result.accepted < result.drafted && row[2 * result.accepted] &&
                       row[2 * result.accepted + 1] == static_cast<uint32_t>(lane.tokens[result.accepted + 1])) {
                    ++result.accepted;
                }

                const uint32_t limit = std::min(1 + result.accepted, static_cast<uint32_t>(lane.max_emit));
                for (uint32_t j = 0; j < limit; ++j) {
                    if (!row[2 * j]) {
                        result.nonfinite = true;
                        any_nonfinite = true;
                        break;
                    }
                    const uint32_t token = row[2 * j + 1];
                    result.emitted[result.count++] = token;
                    if (std::find(lane.stop_tokens.begin(), lane.stop_tokens.end(), token) != lane.stop_tokens.end()) {
                        break;
                    }
                }
                row += 2 * lengths[i];
            }
        } else {
            for (size_t i = 0; i < lanes.size(); ++i) {
                const auto& lane = lanes[i];
                auto& result = results[i];
                const int rows_i = lengths[i];
                const int k_i = rows_i - 1;
                result.drafted = static_cast<uint32_t>(k_i);
                const uint32_t emit_limit = std::min(static_cast<uint32_t>(rows_i),
                                                     static_cast<uint32_t>(lane.max_emit));
                const auto is_stop = [&](uint32_t tok) {
                    return std::find(lane.stop_tokens.begin(), lane.stop_tokens.end(), tok) !=
                           lane.stop_tokens.end();
                };
                if (lane.sample != nullptr && !lane.draft_q_probs.empty()) {
                    const uint32_t draft_check = std::min(static_cast<uint32_t>(k_i), emit_limit);
                    bool rejected = false;
                    bool stopped = false;
                    for (uint32_t r = 0; r < draft_check; ++r) {
                        const uint32_t* w = lane_rej[i][r].data<uint32_t>();
                        if (!w[0]) {
                            result.nonfinite = true;
                            any_nonfinite = true;
                            rejected = true;
                            break;
                        }
                        const uint32_t token = w[2];
                        result.emitted[result.count++] = token;
                        if (!w[1]) {
                            rejected = true;
                            break;
                        }
                        ++result.accepted;
                        if (is_stop(token)) {
                            stopped = true;
                            break;
                        }
                    }
                    if (!result.nonfinite && !rejected && !stopped &&
                        result.accepted == static_cast<uint32_t>(k_i) && result.count < emit_limit) {
                        const uint32_t* bw = lane_bonus[i]->data<uint32_t>();
                        if (!bw[0]) {
                            result.nonfinite = true;
                            any_nonfinite = true;
                        } else {
                            result.emitted[result.count++] = bw[1];
                        }
                    }
                } else {
                    const uint32_t* row = lane_direct_readout[i]->data<uint32_t>();
                    for (uint32_t r = 0; r < emit_limit; ++r) {
                        if (!row[2 * r]) {
                            result.nonfinite = true;
                            any_nonfinite = true;
                            break;
                        }
                        const uint32_t token = row[2 * r + 1];
                        result.emitted[result.count++] = token;
                        if (r + 1 == static_cast<uint32_t>(rows_i) ||
                            token != static_cast<uint32_t>(lane.tokens[r + 1])) {
                            break;
                        }
                        ++result.accepted;
                        if (is_stop(token)) {
                            break;
                        }
                    }
                }
            }
        }
        if (any_nonfinite) {
            discard();
            for (auto& result : results) result.count = 0;
            return results;
        }

        // Keep every mark active until lane rollbacks and DSpark injection have all succeeded.
        for (size_t i = 0; i < lanes.size(); ++i) {
            sessions[i]->cursor += lengths[i];
            sessions[i]->rollback_step(marks[i], static_cast<int>(results[i].count),
                                       lanes[i].tokens.data(), masks[i] ? masks[i]->data() : nullptr);
        }

        if (track_dspark) {
            for (size_t i = 0; i < lanes.size(); ++i) {
                dspark_marks[i].clear();
                dspark_marks[i].reserve(sessions[i]->dspark_rings.size());
                for (const auto& ring : sessions[i]->dspark_rings) {
                    dspark_marks[i].push_back(ring.capture_cow());
                }
            }
            std::vector<int> kept_lengths(lanes.size(), 0);
            bool all_kept = true;
            for (size_t i = 0; i < lanes.size(); ++i) {
                kept_lengths[i] = static_cast<int>(results[i].count);
                if (kept_lengths[i] != lengths[i]) all_kept = false;
            }
            std::vector<Array> kept_taps;
            kept_taps.reserve(verify_taps.size());
            if (all_kept) {
                kept_taps = std::move(verify_taps);
            } else {
                for (const auto& t : verify_taps) {
                    std::vector<Array> parts;
                    parts.reserve(lanes.size());
                    int off = 0;
                    for (size_t i = 0; i < lanes.size(); ++i) {
                        if (kept_lengths[i] > 0) {
                            parts.push_back(mx::slice(t, {off, 0}, {off + kept_lengths[i], cfg.hidden_size}));
                        }
                        off += lengths[i];
                    }
                    kept_taps.push_back(parts.size() == 1 ? std::move(parts[0]) : mx::concatenate(std::move(parts), 0));
                }
            }
            inject_dspark_context_kv_cohort(model.weights, model.prefix, cfg, sessions,
                                            kept_taps, starts, kept_lengths, true);
            std::vector<Array> dspark_roots;
            for (const Session* session : sessions) {
                for (const auto& ring : session->dspark_rings) {
                    dspark_roots.push_back(ring.ring_array());
                }
            }
            if (active_profile) {
                profile_eval(ProfilePhase::sync_eval, dspark_roots);
            } else {
                vf::async_eval(std::move(dspark_roots));
            }
            for (auto& lane_marks : dspark_marks) lane_marks.clear();
        }

        for (size_t i = 0; i < marked; ++i) sessions[i]->commit_step(marks[i]);
        marked = 0;

        if (profile) {
            for (size_t i = 0; i < lanes.size(); ++i) {
                profile->totals.committed_tokens += results[i].count;
                profile->totals.accepted_tokens += results[i].accepted;
            }
        }
        return results;
    } catch (...) {
        discard();
        throw;
    }
}

DsparkProposal forward_dspark_propose(const Model& model,
                                      Session& session,
                                      uint32_t anchor_token,
                                      int max_drafts,
                                      float confidence_threshold,
                                      bool exact_lanes,
                                      bool causal_block_for_test,
                                      bool always_eval_confidence,
                                      const sampling::Params* sample) {
    session.check_not_paused();
    std::optional<ProfileScope> profile;
    const std::array profile_lanes{&session};
    begin_profile(profile, profile_lanes, model.config, false, false);
    ProfileTimer draft(profile ? &profile->totals.phase(ProfilePhase::dspark_draft) : nullptr);
    return propose_dspark_block(model.weights, model.prefix, model.config, session,
                                anchor_token, max_drafts, confidence_threshold,
                                exact_lanes, causal_block_for_test, always_eval_confidence,
                                model.dspark_woa8_policies, sample);
}

std::vector<DsparkProposal> forward_dspark_propose_batch(
    const Model& model,
    std::span<const DsparkProposeLane> lanes,
    float confidence_threshold,
    bool exact_lanes,
    bool causal_block_for_test,
    bool always_eval_confidence) {
    std::vector<Session*> profile_lanes;
    profile_lanes.reserve(lanes.size());
    for (const auto& lane : lanes) {
        if (lane.session) {
            lane.session->check_not_paused();
            profile_lanes.push_back(const_cast<Session*>(lane.session));
        }
    }
    std::optional<ProfileScope> profile;
    if (!profile_lanes.empty()) {
        begin_profile(profile, profile_lanes, model.config, false, false);
    }
    ProfileTimer draft(profile ? &profile->totals.phase(ProfilePhase::dspark_draft) : nullptr);
    return propose_dspark_block_batch(model.weights, model.prefix, model.config, lanes,
                                      confidence_threshold, exact_lanes,
                                      causal_block_for_test, always_eval_confidence,
                                      model.dspark_woa8_policies);
}

namespace {

// Set VESPERFORGE_DSV41_DECODE_PREWARM=0 to disable load-time decode and request kernel prewarm.
bool decode_prewarm_enabled() {
    const char* env = std::getenv("VESPERFORGE_DSV41_DECODE_PREWARM");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

void prewarm_long_indexer(const Config& cfg) {
    if (cfg.candidate_source_layer < 0 || cfg.index_topk <= 0 || stock_indexer_control() ||
        !use_compact_cone(cfg, cfg.max_position_embeddings) ||
        !indexer_nax_route(mx::bfloat16, cfg.index_n_heads, cfg.index_head_dim, cfg.index_k_group_size)) {
        return;
    }

    std::vector<Array> roots;
    const int block = cfg.candidate_block_size;
    const int candidate_limit = cfg.candidate_topk_blocks;
    const int candidate_blocks = 1 + (cfg.max_position_embeddings - 1) / block;
    // Warm constant and device bindings for the candidate visible lengths.
    for (const int rows : {1, 8}) {
        for (const int count : {candidate_limit + 1, kIndexerCandSegmentedThreshold + 1}) {
            if (count > candidate_blocks) break;
            const std::vector<int32_t> visible(rows, count * block);
            const auto ranks = mx::full({rows, count}, 0x7FFF, mx::uint16);
            auto [mask, blocks] = cohort_cand_mask_topk_gpu(ranks, visible, block, candidate_limit);
            roots.push_back(std::move(mask));
            roots.push_back(std::move(blocks));
        }
        mx::eval(roots);
        roots.clear();
    }

    // MLX binds inputs below eight elements in constant memory. One row of
    // selector metadata is constant, while two rows use a device binding.
    // Use eight compact blocks and mask words to match the real device bindings.
    constexpr int compact_blocks = 8;
    constexpr int mask_words = 8;
    const int compact_width = compact_blocks * block;
    const int stride = cfg.packed_index_k_bytes_per_row();
    const std::array<Array, 1> slabs{mx::zeros({compact_width, stride}, mx::uint8)};
    const std::array<int32_t, 2> slab_ids{0, 0}, src_rows{0, 1};
    for (const int rows : {1, 2}) {
        for (const int width : {kIndexerTopkShortThreshold + 1, kIndexerTopkSegmentedThreshold + 1}) {
            if (width > cfg.max_position_embeddings) break;
            const std::vector<int32_t> visible(rows, width);
            const auto ranks = mx::full({rows, width}, 0x7FFF, mx::uint16);
            roots.push_back(indexer_topk_ragged_hist_gpu(ranks, visible, cfg.index_topk));
        }
        const std::vector<int32_t> visible(rows, compact_width);
        const auto query = mx::zeros({rows, cfg.index_n_heads, cfg.index_head_dim}, mx::bfloat16);
        const auto weight = mx::ones({rows, cfg.index_n_heads}, mx::bfloat16);
        const auto mask = mx::full({rows, mask_words}, UINT32_MAX, mx::uint32);
        const auto blocks = mx::tile(mx::reshape(mx::arange(0, compact_blocks, mx::int32), {1, compact_blocks}),
                                     {rows, 1});
        const auto scores = indexer_score_nax_cohort_chunk_gpu<false>(
            query, weight, mask, slabs, visible, std::span(slab_ids).first(rows), std::span(src_rows).first(rows),
            compact_width, true, block, mask_words, stride, cfg.index_k_group_size, &blocks);
        if (rows == 1) {
            roots.push_back(indexer_score_nax_cohort_chunk_gpu<false>(
                query, weight, mask, slabs, visible, std::span(slab_ids).first(1), std::span(src_rows).first(1),
                compact_width, true, block, mask_words, stride, cfg.index_k_group_size, nullptr).front());
        }
        roots.push_back(indexer_topk_ragged_hist_gpu(scores.front(), visible,
                                                   std::min(cfg.index_topk, compact_width), &blocks, block));
        mx::eval(roots);
        roots.clear();
    }
}

struct RestorePrewarmCalls {
    uint64_t saved_affine;
    decltype(row_exact_qmv::calls) saved_row_exact;
    uint64_t saved_row_exact_register_tile;
    uint64_t saved_shared;
    uint64_t saved_moe_fused;
    uint64_t saved_trellis_moe_nax;
    uint64_t saved_trellis_moe_prefill_int8;
    uint64_t saved_trellis_moe_prefill_int8_paired_gu;
    uint64_t saved_trellis_moe_exact_prefill;
    uint64_t saved_trellis_moe_folded;
    uint64_t saved_trellis_rows;
    uint64_t saved_trellis_sibling_group;
    uint64_t saved_trellis_shared_rotate;
    uint64_t saved_trellis_paired_swiglu;
    uint64_t saved_trellis_exact_prefill;
    uint64_t saved_trellis_nax_prefill;
    uint64_t saved_trellis_nax_prefill_preunpack;
    uint64_t saved_trellis_prefill_int8;
    uint64_t saved_trellis_prefill_int8_preunpack;
    uint64_t saved_trellis_shared_swiglu_quant;
    uint64_t saved_trellis_dense_quant_wide_rot_vec;
    uint64_t saved_trellis_rms_norm_rot512;
    uint64_t saved_trellis_grouped_rotate_8x1024;
    uint64_t saved_moe_w2_union;
    uint64_t saved_moe_w2_compact;
    decltype(moe_gate_four_row_calls) saved_gate_four_row;
    decltype(moe_gate_single_pass_calls) saved_gate_single_pass;
    uint64_t saved_ragged_ratio0;
    uint64_t saved_owner_ratio1_siblings;
    uint64_t saved_woa_input;
    uint64_t saved_woa_input_lanes;
    uint64_t saved_swa_stitch;
    uint64_t saved_cone_gather;
    uint64_t saved_cone_compact;
    uint64_t saved_hc_chain;
    RestorePrewarmCalls() noexcept
        : saved_affine(affine_gemv::calls),
          saved_row_exact(row_exact_qmv::calls),
          saved_row_exact_register_tile(row_exact_qmv::register_tile_calls),
          saved_shared(shared_ffn::calls),
          saved_moe_fused(moe_fused::calls),
          saved_trellis_moe_nax(trellis_moe::nax_launches),
          saved_trellis_moe_prefill_int8(trellis_moe::prefill_int8_calls),
          saved_trellis_moe_prefill_int8_paired_gu(trellis_moe::prefill_int8_paired_gu_calls),
          saved_trellis_moe_exact_prefill(trellis_moe::exact_prefill_calls),
          saved_trellis_moe_folded(trellis_moe::folded_calls),
          saved_trellis_rows(trellis::nax_rows_calls),
          saved_trellis_sibling_group(trellis::nax_sibling_group_calls),
          saved_trellis_shared_rotate(trellis::nax_shared_rotate_calls),
          saved_trellis_paired_swiglu(trellis::nax_paired_swiglu_calls),
          saved_trellis_exact_prefill(trellis::exact_prefill_calls),
          saved_trellis_nax_prefill(trellis::nax_prefill_calls),
          saved_trellis_nax_prefill_preunpack(trellis::nax_prefill_preunpack_calls),
          saved_trellis_prefill_int8(trellis::prefill_int8_calls),
          saved_trellis_prefill_int8_preunpack(trellis::prefill_int8_preunpack_calls),
          saved_trellis_shared_swiglu_quant(trellis::shared_swiglu_quant_calls),
          saved_trellis_dense_quant_wide_rot_vec(trellis::dense_quant_wide_rot_vec_hits.load(std::memory_order_relaxed)),
          saved_trellis_rms_norm_rot512(trellis::rms_norm_rot512_hits.load(std::memory_order_relaxed)),
          saved_trellis_grouped_rotate_8x1024(trellis::grouped_rotate_8x1024_hits.load(std::memory_order_relaxed)),
          saved_moe_w2_union(moe_fused::w2_union_calls),
          saved_moe_w2_compact(moe_fused::w2_compact_calls),
          saved_gate_four_row(moe_gate_four_row_calls),
          saved_gate_single_pass(moe_gate_single_pass_calls),
          saved_ragged_ratio0(ragged_ratio0_batch_calls().load(std::memory_order_relaxed)),
          saved_owner_ratio1_siblings(owner_ratio1_sibling_calls().load(std::memory_order_relaxed)),
          saved_woa_input(woa_input_calls),
          saved_woa_input_lanes(woa_input_lanes_calls),
          saved_swa_stitch(swa_rope_pack_fp8_stitch_hits.load(std::memory_order_relaxed)),
          saved_cone_gather(cone_gather_midpoint_lanes_calls),
          saved_cone_compact(cone_compact_spans_calls),
          saved_hc_chain(detail::hc_chain_calls) {}
    ~RestorePrewarmCalls() noexcept {
        affine_gemv::calls = saved_affine;
        row_exact_qmv::calls = saved_row_exact;
        row_exact_qmv::register_tile_calls = saved_row_exact_register_tile;
        shared_ffn::calls = saved_shared;
        moe_fused::calls = saved_moe_fused;
        moe_fused::w2_union_calls = saved_moe_w2_union;
        moe_fused::w2_compact_calls = saved_moe_w2_compact;
        trellis_moe::nax_launches = saved_trellis_moe_nax;
        trellis_moe::prefill_int8_calls = saved_trellis_moe_prefill_int8;
        trellis_moe::prefill_int8_paired_gu_calls = saved_trellis_moe_prefill_int8_paired_gu;
        trellis_moe::exact_prefill_calls = saved_trellis_moe_exact_prefill;
        trellis_moe::folded_calls = saved_trellis_moe_folded;
        trellis::nax_rows_calls = saved_trellis_rows;
        trellis::nax_sibling_group_calls = saved_trellis_sibling_group;
        trellis::nax_shared_rotate_calls = saved_trellis_shared_rotate;
        trellis::nax_paired_swiglu_calls = saved_trellis_paired_swiglu;
        trellis::exact_prefill_calls = saved_trellis_exact_prefill;
        trellis::nax_prefill_calls = saved_trellis_nax_prefill;
        trellis::nax_prefill_preunpack_calls = saved_trellis_nax_prefill_preunpack;
        trellis::prefill_int8_calls = saved_trellis_prefill_int8;
        trellis::prefill_int8_preunpack_calls = saved_trellis_prefill_int8_preunpack;
        trellis::shared_swiglu_quant_calls = saved_trellis_shared_swiglu_quant;
        trellis::dense_quant_wide_rot_vec_hits.store(saved_trellis_dense_quant_wide_rot_vec, std::memory_order_relaxed);
        trellis::rms_norm_rot512_hits.store(saved_trellis_rms_norm_rot512, std::memory_order_relaxed);
        trellis::grouped_rotate_8x1024_hits.store(saved_trellis_grouped_rotate_8x1024, std::memory_order_relaxed);
        moe_gate_four_row_calls = saved_gate_four_row;
        moe_gate_single_pass_calls = saved_gate_single_pass;
        ragged_ratio0_batch_calls().store(saved_ragged_ratio0, std::memory_order_relaxed);
        owner_ratio1_sibling_calls().store(saved_owner_ratio1_siblings, std::memory_order_relaxed);
        woa_input_calls = saved_woa_input;
        woa_input_lanes_calls = saved_woa_input_lanes;
        swa_rope_pack_fp8_stitch_hits.store(saved_swa_stitch, std::memory_order_relaxed);
        cone_gather_midpoint_lanes_calls = saved_cone_gather;
        cone_compact_spans_calls = saved_cone_compact;
        detail::hc_chain_calls = saved_hc_chain;
    }
};

// Keeps the thread-local dispatch counters of every route a request prewarm can reach.
struct RestoreRequestCalls {
    RestorePrewarmCalls prewarm;
    uint64_t saved_bf16 = bf16_gemv::calls;
    uint64_t saved_bf16_woa8 = bf16_gemv::woa8_calls;
    uint64_t saved_mxfp8 = mxfp8_gemv::calls;
    uint64_t saved_markov = dspark_markov_fused_calls;
    uint64_t saved_compressor = affine_gemv::q8_compressor_calls;
    uint64_t saved_compressor_gen = affine_gemv::f32_pair_gen_calls;
    uint64_t saved_taps = dspark_tap_concat_calls;
    uint64_t saved_dspark_kv_spans = dspark_kv_rope_quant_spans_calls;
    uint64_t saved_tail_readout = cohort_tail_readout_batch_calls;
    uint64_t saved_readout = verify_bf16_readout_calls;
    uint64_t saved_seg_down = dsv41_prefill_seg::down_calls;
    uint64_t saved_paired_four = row_exact_qmv::paired_four_calls;
    uint64_t saved_fast_hot = fast_hot_weight_calls;
    SelectTopkStats saved_select_topk = g_select_topk_stats;
    ~RestoreRequestCalls() noexcept {
        bf16_gemv::calls = saved_bf16;
        bf16_gemv::woa8_calls = saved_bf16_woa8;
        mxfp8_gemv::calls = saved_mxfp8;
        dspark_markov_fused_calls = saved_markov;
        affine_gemv::q8_compressor_calls = saved_compressor;
        affine_gemv::f32_pair_gen_calls = saved_compressor_gen;
        dspark_tap_concat_calls = saved_taps;
        dspark_kv_rope_quant_spans_calls = saved_dspark_kv_spans;
        cohort_tail_readout_batch_calls = saved_tail_readout;
        verify_bf16_readout_calls = saved_readout;
        dsv41_prefill_seg::down_calls = saved_seg_down;
        row_exact_qmv::paired_four_calls = saved_paired_four;
        fast_hot_weight_calls = saved_fast_hot;
        g_select_topk_stats = saved_select_topk;
    }
};

// Pauses the process-wide dispatch counters on this thread while a request prewarm runs.
struct PauseProcessCounters {
    bool saved = process_counters_paused;
    PauseProcessCounters() noexcept { process_counters_paused = true; }
    ~PauseProcessCounters() noexcept { process_counters_paused = saved; }
};

}  // namespace

DecodePrewarmStats prewarm_decode(const Model& model) {
    if (!decode_prewarm_enabled() || mx::default_device() != mx::Device::gpu) {
        return {};
    }
    const auto& cfg = model.config;
    const bool warm_affine = affine_gemv::enabled();
    const bool warm_shared = shared_ffn::enabled();
    const bool warm_moe = moe_fused::enabled();
    const bool warm_moe_batch = warm_moe && moe_fused::batch_enabled();
    const bool warm_hc_post =
        cfg.hc_mult == dsv41_prefill_seg::hc_post_streams &&
        cfg.shared_experts > 0 &&
        cfg.hidden_size >= 8 && (cfg.hidden_size % 4) == 0 &&
        ((cfg.num_layers > 0 && cfg.moe_experts > 0 && cfg.moe_topk > 0) ||
         (cfg.has_dspark() && cfg.dspark_n_routed_experts > 0 && cfg.dspark_num_experts_per_tok > 0));
    const RestorePrewarmCalls restore;
    std::map<std::pair<int, int>, Array> zero_inputs;
    std::map<std::pair<int, int>, Array> idx_inputs;
    std::map<std::pair<int, int>, Array> sw_inputs;
    std::map<int, Array> union_tables;
    std::map<std::pair<int, int>, moe_fused::CompactRouteTable> compact_tables;
    std::map<std::tuple<int, int, int>, Array> wact_inputs;
    std::vector<Array> held_inputs;
    std::vector<Array> roots;
    auto clear_temps = [&]() noexcept {
        roots.clear();
        held_inputs.clear();
        wact_inputs.clear();
        compact_tables.clear();
        union_tables.clear();
        sw_inputs.clear();
        idx_inputs.clear();
        zero_inputs.clear();
    };
    try {
        const auto& weights = model.weights;
        if (const auto& head = weights.packed_head) packed_head::prewarm(*head);
        const std::string embed_key = model.key("embed");

        auto zeros_for = [&](int rows, int cols) -> const Array& {
            auto it = zero_inputs.find({rows, cols});
            if (it == zero_inputs.end()) {
                it = zero_inputs.emplace(std::make_pair(rows, cols),
                                         mx::zeros({rows, cols}, mx::bfloat16)).first;
            }
            return it->second;
        };
        auto idx_for = [&](int rows, int topk) -> const Array& {
            auto it = idx_inputs.find({rows, topk});
            if (it == idx_inputs.end()) {
                it = idx_inputs.emplace(std::make_pair(rows, topk),
                                        mx::zeros({rows, topk}, mx::uint32)).first;
            }
            return it->second;
        };
        auto sw_for = [&](int rows, int topk) -> const Array& {
            auto it = sw_inputs.find({rows, topk});
            if (it == sw_inputs.end()) {
                it = sw_inputs.emplace(std::make_pair(rows, topk),
                                       mx::zeros({rows, topk}, mx::float32)).first;
            }
            return it->second;
        };
        auto union_table_for = [&](int topk) -> const Array& {
            auto it = union_tables.find(topk);
            if (it == union_tables.end()) {
                it = union_tables.emplace(topk, moe_fused::expert_union(idx_for(4, topk))).first;
            }
            return it->second;
        };
        auto compact_table_for = [&](int topk, int experts) -> const moe_fused::CompactRouteTable& {
            const int cap = moe_fused::compact_expert_cap(experts);
            const std::pair<int, int> key{topk, cap};
            auto it = compact_tables.find(key);
            if (it == compact_tables.end()) {
                it = compact_tables.emplace(key, moe_fused::expert_union_compact(idx_for(20, topk), experts)).first;
            }
            return it->second;
        };
        auto wact_for = [&](int rows, int topk, int inter) -> const Array& {
            const std::tuple<int, int, int> key{rows, topk, inter};
            auto it = wact_inputs.find(key);
            if (it == wact_inputs.end()) {
                it = wact_inputs.emplace(key, mx::zeros({rows, topk, 1, inter}, mx::bfloat16)).first;
            }
            return it->second;
        };

        using ShapeKey = std::tuple<int, int, int, int>;
        struct AffineTarget {
            const Array* weight;
            const Array* scales;
            const Array* biases;
            Quant params;
            int k;
        };
        std::map<ShapeKey, AffineTarget> affine_shapes;
        if (warm_affine) {
            const bool warm_row_exact = mx::metal::is_nax_available();
            std::set<std::pair<ShapeKey, int>> row_exact_shapes;
            constexpr std::string_view suffix = ".weight";
            for (const auto& entry : weights.tensors) {
                const auto& name = entry.first;
                const auto& weight = entry.second;
                if (!name.ends_with(suffix)) {
                    continue;
                }
                const std::string prefix = name.substr(0, name.size() - suffix.size());
                if (prefix == embed_key || prefix.ends_with(".embed") ||
                    weights.is_iq4_nl(prefix) || !weights.affine(prefix) ||
                    !weights.has(prefix + ".scales") || !weights.has(prefix + ".biases")) {
                    continue;
                }
                const auto& scales = weights.get(prefix + ".scales");
                const auto& biases = weights.get(prefix + ".biases");
                const auto params = weights.quant(prefix);
                if ((params.bits != 4 && params.bits != 8) ||
                    (params.group_size != 32 && params.group_size != 64 && params.group_size != 128)) {
                    continue;
                }
                if (weight.ndim() != 2 || scales.ndim() != 2 || biases.ndim() != 2 ||
                    weight.dtype() != mx::uint32 ||
                    scales.dtype() != mx::bfloat16 || biases.dtype() != mx::bfloat16 ||
                    !weight.flags().row_contiguous || !scales.flags().row_contiguous ||
                    !biases.flags().row_contiguous) {
                    continue;
                }
                const int n = weight.shape(0);
                const int k = scales.shape(1) * params.group_size;
                const int min_k_block = (params.bits == 4) ? 256 : 128;
                const int pack_factor = 32 / params.bits;
                if (n <= 0 || k < 512 || (k % min_k_block) != 0 || (k % params.group_size) != 0 ||
                    weight.shape(1) != k / pack_factor ||
                    scales.shape(0) != n || biases.shape(0) != n ||
                    biases.shape(1) != scales.shape(1)) {
                    continue;
                }
                const ShapeKey shape{params.bits, params.group_size, k, n};
                affine_shapes.try_emplace(shape, AffineTarget{&weight, &scales, &biases, params, k});
                if (warm_row_exact) {
                    for (const int rows : {6, 8, 15}) {
                        if (prefer_row_exact_affine(prefix, rows, k, n, params) &&
                            row_exact_shapes.emplace(shape, rows).second) {
                            if (auto out = row_exact_qmv::project(zeros_for(rows, k), weight, scales, biases,
                                                                  params.group_size, params.bits)) {
                                roots.push_back(std::move(*out));
                            }
                        }
                    }
                }
            }
        }

        struct SharedFfnTarget {
            const Array* w1;
            const Array* s1;
            const Array* b1;
            const Array* w3;
            const Array* s3;
            const Array* b3;
            Quant params;
            int k;
        };
        std::map<ShapeKey, SharedFfnTarget> shared_shapes;
        if (warm_shared && cfg.shared_experts > 0) {
            auto collect_shared = [&](const std::string& base) {
                const std::string sp = base + ".ffn.shared_experts";
                const std::string k1 = sp + ".w1";
                const std::string k3 = sp + ".w3";
                if (weights.is_iq4_nl(k1) || weights.is_iq4_nl(k3) ||
                    !weights.affine(k1) || !weights.affine(k3) ||
                    !weights.has(k1 + ".weight") || !weights.has(k1 + ".scales") || !weights.has(k1 + ".biases") ||
                    !weights.has(k3 + ".weight") || !weights.has(k3 + ".scales") || !weights.has(k3 + ".biases")) {
                    return;
                }
                const auto q1 = weights.quant(k1);
                const auto q3 = weights.quant(k3);
                if (q1.group_size != q3.group_size || q1.bits != q3.bits ||
                    (q1.bits != 4 && q1.bits != 8) ||
                    (q1.group_size != 32 && q1.group_size != 64 && q1.group_size != 128)) {
                    return;
                }
                const auto& w1 = weights.get(k1 + ".weight");
                const auto& s1 = weights.get(k1 + ".scales");
                const auto& b1 = weights.get(k1 + ".biases");
                const auto& w3 = weights.get(k3 + ".weight");
                const auto& s3 = weights.get(k3 + ".scales");
                const auto& b3 = weights.get(k3 + ".biases");
                if (w1.ndim() != 2 || w1.dtype() != mx::uint32 || w1.shape(0) <= 0 ||
                    w3.shape() != w1.shape() || w3.dtype() != mx::uint32 ||
                    s1.ndim() != 2 || s1.shape(1) <= 0 ||
                    s1.dtype() != mx::bfloat16 || b1.dtype() != mx::bfloat16 ||
                    s3.dtype() != mx::bfloat16 || b3.dtype() != mx::bfloat16 ||
                    !w1.flags().row_contiguous || !s1.flags().row_contiguous || !b1.flags().row_contiguous ||
                    !w3.flags().row_contiguous || !s3.flags().row_contiguous || !b3.flags().row_contiguous) {
                    return;
                }
                const int n = w1.shape(0);
                const int k = s1.shape(1) * q1.group_size;
                const int values_per_thread = (q1.bits == 4) ? 16 : 8;
                const int block_size = 32 * values_per_thread;
                const mx::Shape affine_shape{n, k / q1.group_size};
                if (k <= 0 || (k % block_size) != 0 || (k % q1.group_size) != 0 ||
                    (q1.group_size % values_per_thread) != 0 ||
                    w1.shape(1) != static_cast<int64_t>(k) * q1.bits / 32 ||
                    s1.shape() != affine_shape || b1.shape() != affine_shape ||
                    s3.shape() != affine_shape || b3.shape() != affine_shape) {
                    return;
                }
                shared_shapes.try_emplace(
                    ShapeKey{q1.bits, q1.group_size, k, n},
                    SharedFfnTarget{&w1, &s1, &b1, &w3, &s3, &b3, q1, k});
            };
            for (int layer = 0; layer < cfg.num_layers; ++layer) {
                collect_shared(model.layer_key(layer));
            }
            if (cfg.has_dspark()) {
                for (int s = 0; s < cfg.dspark_num_stages; ++s) {
                    collect_shared(model.key("mtp." + std::to_string(s)));
                }
            }
        }

        using MoeW13ShapeKey = std::tuple<int, int, int, int, int>;
        struct MoeW13Target {
            const Array* w1_w;
            const Array* w1_s;
            const Array* w1_b;
            const Array* w3_w;
            const Array* w3_s;
            const Array* w3_b;
            int bits;
            int group_size;
            int k;
            int topk;
            bool warm_single;
            bool warm_batch;
        };
        struct Mxfp4MoeW13Target {
            const Array* w1_w;
            const Array* w1_s;
            const Array* w3_w;
            const Array* w3_s;
            int k;
            int topk;
            int experts;
        };
        using W2ShapeKey = std::tuple<int, int, int, int>;
        struct MoeW2Target {
            const Array* w2_w;
            const Array* w2_s;
            const Array* w2_b;
            int bits;
            int group_size;
            int inter;
            int topk;
        };
        struct Mxfp4MoeW2Target {
            const Array* w2_w;
            const Array* w2_s;
            int inter;
            int topk;
            int experts;
        };
        std::map<MoeW13ShapeKey, MoeW13Target> moe_w13_shapes;
        std::map<W2ShapeKey, MoeW2Target> moe_w2_shapes;
        std::map<std::tuple<int, int, int>, Mxfp4MoeW13Target> mxfp4_moe_w13_shapes;
        std::map<std::pair<int, int>, Mxfp4MoeW2Target> mxfp4_moe_w2_shapes;
        if (warm_moe) {
            auto collect_moe = [&](const std::string& base, int topk) {
                if (topk < 1 || topk > moe_fused::kMaxTopK) {
                    return;
                }
                const std::string ep = base + ".ffn.experts";
                if (const auto* rotation = weights.rotation(ep);
                    rotation && rotation->gate != rotation->up) {
                    return;
                }
                const std::string k1 = ep + ".w1";
                if (!weights.has(k1 + ".scales")) {
                    return;
                }
                const auto& w1_s = weights.get(k1 + ".scales");
                if (w1_s.ndim() != 3 || w1_s.shape(2) <= 0) {
                    return;
                }
                const auto q1 = weights.quant(k1);
                if (!moe_fused::supported_affine_group(q1.group_size)) {
                    return;
                }
                const int k_in = w1_s.shape(2) * q1.group_size;
                if (k_in < 512 || (k_in % 512) != 0) {
                    return;
                }
                const auto w13_single = moe_fused::check_layout(
                    zeros_for(1, k_in), idx_for(1, topk), sw_for(1, topk), weights, ep);
                const auto w13_batch = warm_moe_batch
                    ? moe_fused::check_layout(
                          zeros_for(4, k_in), idx_for(4, topk), sw_for(4, topk), weights, ep)
                    : std::nullopt;
                const auto& w13 = w13_single ? w13_single : w13_batch;
                if (!w13) {
                    return;
                }
                const std::string k3 = ep + ".w3";
                const auto& w1_w = weights.get(k1 + ".weight");
                const auto& w3_w = weights.get(k3 + ".weight");
                const auto& w3_s = weights.get(k3 + ".scales");
                const int experts = w1_w.shape(0);
                const int inter = w1_w.shape(1);
                if (w13->mode == QuantMode::mxfp4) {
                    mxfp4_moe_w13_shapes.try_emplace(
                        std::tuple<int, int, int>{k_in, inter, topk},
                        Mxfp4MoeW13Target{&w1_w, &w1_s, &w3_w, &w3_s, k_in, topk, experts});
                } else {
                    const auto& w1_b = weights.get(k1 + ".biases");
                    const auto& w3_b = weights.get(k3 + ".biases");
                    auto [it, inserted] = moe_w13_shapes.try_emplace(
                        MoeW13ShapeKey{w13->bits, w13->group_size, k_in, inter, topk},
                        MoeW13Target{&w1_w, &w1_s, &w1_b, &w3_w, &w3_s, &w3_b,
                                     w13->bits, w13->group_size, k_in, topk,
                                     w13_single.has_value(), w13_batch.has_value()});
                    if (!inserted) {
                        it->second.warm_single = it->second.warm_single || w13_single.has_value();
                        it->second.warm_batch = it->second.warm_batch || w13_batch.has_value();
                    }
                }

                if (warm_moe_batch) {
                    const std::string k2 = ep + ".w2";
                    if (moe_fused::has_packed_affine(weights, k2)) {
                        const auto q2 = weights.quant(k2);
                        if (moe_fused::supported_affine_spec(q2.bits, q2.group_size, 4)) {
                            const int w2_v = moe_fused::affine_values_per_thread(q2.bits, q2.group_size, inter);
                            if (inter % w2_v == 0 && q2.group_size % w2_v == 0 &&
                                moe_fused::packed_affine_layout(
                                    weights, k2, experts, k_in, inter, q2.bits, q2.group_size)) {
                                const auto& w2_w = weights.get(k2 + ".weight");
                                const auto& w2_s = weights.get(k2 + ".scales");
                                const auto& w2_b = weights.get(k2 + ".biases");
                                moe_w2_shapes.try_emplace(
                                    W2ShapeKey{q2.bits, q2.group_size, inter, k_in},
                                    MoeW2Target{&w2_w, &w2_s, &w2_b, q2.bits, q2.group_size, inter, topk});
                            }
                        }
                    } else if (moe_fused::has_packed_mxfp4(weights, k2)) {
                        const auto q2 = weights.quant(k2);
                        if (q2.group_size == 32 && q2.bits == 4 &&
                            moe_fused::packed_mxfp4_layout(weights, k2, experts, k_in, inter)) {
                            const auto& w2_w = weights.get(k2 + ".weight");
                            const auto& w2_s = weights.get(k2 + ".scales");
                            mxfp4_moe_w2_shapes.try_emplace(
                                std::pair<int, int>{inter, k_in},
                                Mxfp4MoeW2Target{&w2_w, &w2_s, inter, topk, experts});
                        }
                    }
                }
            };
            for (int layer = 0; layer < cfg.num_layers; ++layer) {
                collect_moe(model.layer_key(layer), cfg.moe_topk);
            }
            if (cfg.has_dspark()) {
                for (int s = 0; s < cfg.dspark_num_stages; ++s) {
                    collect_moe(model.key("mtp." + std::to_string(s)), cfg.dspark_num_experts_per_tok);
                }
            }
        }

        std::set<std::pair<int, int>> hc_post_shapes;
        if (warm_hc_post) {
            if (cfg.num_layers > 0 && cfg.moe_experts > 0 && cfg.moe_topk > 0) {
                hc_post_shapes.emplace(cfg.moe_topk, cfg.hidden_size);
            }
            if (cfg.has_dspark() && cfg.dspark_n_routed_experts > 0 && cfg.dspark_num_experts_per_tok > 0) {
                hc_post_shapes.emplace(cfg.dspark_num_experts_per_tok, cfg.hidden_size);
            }
        }

        std::set<int> moe_union_topks;
        if (warm_moe_batch) {
            for (const auto& entry : moe_w13_shapes) {
                moe_union_topks.insert(entry.second.topk);
            }
            for (const auto& entry : mxfp4_moe_w13_shapes) {
                moe_union_topks.insert(entry.second.topk);
            }
        }

        roots.reserve(affine_shapes.size() * 3 + shared_shapes.size() +
                      moe_w13_shapes.size() * (warm_moe_batch ? 2u : 1u) +
                      moe_w2_shapes.size() +
                      mxfp4_moe_w13_shapes.size() * (warm_moe_batch ? 3u : 1u) +
                      mxfp4_moe_w2_shapes.size() * 2u +
                      moe_union_topks.size() * 3u +
                      hc_post_shapes.size() * 2u);
        for (const auto& entry : affine_shapes) {
            const auto& target = entry.second;
            for (const int rows : {2, 3, 4}) {
                if (auto out = affine_gemv::project(
                        zeros_for(rows, target.k),
                        *target.weight, *target.scales, *target.biases, target.params)) {
                    roots.push_back(std::move(*out));
                }
            }
        }
        for (const auto& entry : shared_shapes) {
            const auto& target = entry.second;
            if (auto out = shared_ffn::project_w13_swiglu(
                    zeros_for(4, target.k),
                    *target.w1, *target.s1, *target.b1,
                    *target.w3, *target.s3, *target.b3,
                    target.params.group_size, target.params.bits, cfg.swiglu_limit)) {
                roots.push_back(std::move(*out));
            }
        }
        const bool use_moe_lut = moe_fused::moe_lut_enabled();
        for (const auto& entry : moe_w13_shapes) {
            const auto& target = entry.second;
            if (target.warm_single) {
                roots.push_back(moe_fused::project_w13_swiglu_single(
                    zeros_for(1, target.k),
                    *target.w1_w, *target.w1_s, *target.w1_b,
                    *target.w3_w, *target.w3_s, *target.w3_b,
                    idx_for(1, target.topk), sw_for(1, target.topk),
                    target.bits, cfg.swiglu_limit, use_moe_lut, target.group_size));
            }
            if (target.warm_batch) {
                roots.push_back(moe_fused::project_w13_swiglu_union(
                    zeros_for(4, target.k),
                    *target.w1_w, *target.w1_s, *target.w1_b,
                    *target.w3_w, *target.w3_s, *target.w3_b,
                    sw_for(4, target.topk), union_table_for(target.topk),
                    target.bits, cfg.swiglu_limit, use_moe_lut, target.group_size));
            }
        }
        for (const auto& entry : moe_w2_shapes) {
            const auto& target = entry.second;
            roots.push_back(moe_fused::project_w2_union(
                wact_for(4, target.topk, target.inter),
                *target.w2_w, *target.w2_s, *target.w2_b,
                union_table_for(target.topk), target.bits, use_moe_lut, target.group_size));
        }
        for (const auto& entry : mxfp4_moe_w13_shapes) {
            const auto& target = entry.second;
            roots.push_back(moe_fused::project_w13_swiglu_mxfp4_single(
                zeros_for(1, target.k),
                *target.w1_w, *target.w1_s, *target.w3_w, *target.w3_s,
                idx_for(1, target.topk), sw_for(1, target.topk), cfg.swiglu_limit));
            if (warm_moe_batch) {
                roots.push_back(moe_fused::project_w13_swiglu_mxfp4_union(
                    zeros_for(4, target.k),
                    *target.w1_w, *target.w1_s, *target.w3_w, *target.w3_s,
                    sw_for(4, target.topk), union_table_for(target.topk), cfg.swiglu_limit));
                if (target.experts <= moe_fused::kCompactMaxExperts) {
                    roots.push_back(moe_fused::project_w13_swiglu_mxfp4_union_compact(
                        zeros_for(20, target.k),
                        *target.w1_w, *target.w1_s, *target.w3_w, *target.w3_s,
                        sw_for(20, target.topk), compact_table_for(target.topk, target.experts),
                        cfg.swiglu_limit));
                }
            }
        }
        for (const auto& entry : mxfp4_moe_w2_shapes) {
            const auto& target = entry.second;
            roots.push_back(moe_fused::project_w2_mxfp4_union(
                wact_for(4, target.topk, target.inter),
                *target.w2_w, *target.w2_s, union_table_for(target.topk)));
            if (target.experts <= moe_fused::kCompactMaxExperts) {
                roots.push_back(moe_fused::project_w2_mxfp4_union_compact(
                    wact_for(20, target.topk, target.inter),
                    *target.w2_w, *target.w2_s, compact_table_for(target.topk, target.experts)));
            }
        }
        for (const int topk : moe_union_topks) {
            for (const int rows : {2, 3, 5}) {
                roots.push_back(moe_fused::expert_union(idx_for(rows, topk)));
            }
        }
        if (!hc_post_shapes.empty()) {
            using dsv41_prefill_seg::hc_post_streams;
            held_inputs.reserve(hc_post_shapes.size() * 4u + 5u);
            for (const int rows : {1, 4}) {
                Array hc_post_vec = mx::zeros({rows, hc_post_streams}, mx::float32);
                Array hc_comb = mx::zeros({rows, hc_post_streams, hc_post_streams}, mx::float32);
                held_inputs.push_back(hc_post_vec);
                held_inputs.push_back(hc_comb);
                for (const auto& shape : hc_post_shapes) {
                    const int topk = shape.first;
                    const int dim = shape.second;
                    Array down = mx::zeros({rows, topk, dim}, mx::bfloat16);
                    Array residual = mx::zeros({rows, hc_post_streams, dim}, mx::bfloat16);
                    held_inputs.push_back(down);
                    held_inputs.push_back(residual);
                    if (auto out = moe_sum_routed_shared_hc_post(
                            down, zeros_for(rows, dim), residual, hc_post_vec, hc_comb)) {
                        roots.push_back(std::move(*out));
                    }
                }
            }
        }
        if (cfg.hc_mult == 4 && cfg.hidden_size == 5120) {
            const int streams = cfg.hc_mult;
            const int dim = cfg.hidden_size;
            const int k = streams * dim;
            const Array fn = mx::zeros({24, k}, mx::float32);
            // Decode specializes BM per row count. All larger projections share one tile.
            constexpr int first_prefill = detail::hc_decode_rows + 1;
            const Array residual = mx::contiguous(mx::zeros({first_prefill, streams, dim}, mx::bfloat16));
            for (int rows = 1; rows <= first_prefill; ++rows) {
                roots.push_back(detail::hc_proj_tiled_gpu(
                    mx::slice(residual, {0, 0, 0}, {rows, streams, dim}), fn, rows, k));
            }

            // MLX specializes the mix buffers by address space at eight elements.
            for (const int rows : {1, 2}) {
                const Array h = mx::slice(residual, {0, 0, 0}, {rows, streams, dim});
                const Array pre = make_identity_pre_mix(rows, streams);
                const Array post = mx::zeros({rows, streams}, mx::float32);
                const Array comb = mx::zeros({rows, streams, streams}, mx::float32);
                for (const auto dtype : {mx::bfloat16, mx::float32}) {
                    const Array weight = mx::ones({dim}, dtype);
                    roots.push_back(detail::hc_pre_norm_rms_gpu(h, pre, weight, rows, cfg.norm_eps).first);
                    roots.push_back(detail::hc_post_pre_norm_rms_gpu(
                        zeros_for(rows, dim), h, post, comb, pre, weight, rows, cfg.norm_eps).x_out);
                }
            }
        }
        if (cfg.moe_experts == 384 && cfg.hidden_size == 5120) {
            std::vector<std::string> gate_prefixes;
            for (int layer = 0; layer < cfg.num_layers; ++layer) {
                gate_prefixes.push_back(model.layer_key(layer) + ".ffn.gate");
            }
            const auto gate_dtypes = moe_gate_kernel_dtypes(weights, gate_prefixes);
            const auto warm_gate = [&](const std::set<mx::Dtype>& dtypes, std::initializer_list<int> widths) {
                for (const auto dtype : dtypes) {
                    const Array gate = mx::contiguous(mx::zeros({cfg.moe_experts, cfg.hidden_size}, dtype));
                    mx::eval(gate);
                    for (const int rows : widths) {
                        roots.push_back(moe_gate_four_row_logits(zeros_for(rows, cfg.hidden_size), gate));
                    }
                }
            };
            // The four-row kernel compiles once per row remainder and the single-pass kernel once per row cap.
            warm_gate(gate_dtypes.four_row, {1, 2, 3, 4});
            warm_gate(gate_dtypes.single_pass, {6, 7, 8, 10, 12, 15, 16});
        }

        const auto packed_bf16_zeros = [](int rows, int cols) {
            const size_t bytes = static_cast<size_t>(rows) * cols * mx::bfloat16.size();
            auto buffer = mx::allocator::malloc(bytes);
            std::memset(buffer.buffer().raw_ptr(), 0, bytes);
            return Array(std::move(buffer), {rows, cols}, mx::bfloat16);
        };
        const Array inv_freqs = mx::zeros({cfg.rope_head_dim / 2}, mx::float32);
        if (cfg.rope_head_dim > 0 && cfg.rope_head_dim % 4 == 0 && cfg.head_dim % 4 == 0) {
            const Array positions({0}, {1}, mx::int32);
            const int cols = cfg.num_heads * cfg.head_dim;
            roots.push_back(rope::apply_q_tail_rope_gpu(
                packed_bf16_zeros(1, cols), cfg.num_heads, inv_freqs, positions, cfg.rope_head_dim));
            // Keep the second input alive through evaluation to warm the copy pipeline.
            held_inputs.push_back(packed_bf16_zeros(1, cols));
            roots.push_back(rope::apply_q_tail_rope_gpu(
                held_inputs.back(), cfg.num_heads, inv_freqs, positions, cfg.rope_head_dim));
        }
        if (woa_lanes_enabled() && cfg.o_groups > 0 && cfg.num_heads > 0 &&
            (cfg.num_heads % cfg.o_groups) == 0 && cfg.head_dim > 0 &&
            cfg.rope_head_dim >= 16 && cfg.swa_main_group_size == 32 &&
            ((cfg.num_heads / cfg.o_groups) * cfg.head_dim) % 32 == 0 &&
            (cfg.head_dim % 4) == 0 && (cfg.rope_head_dim % 4) == 0) {
            const Array o0 = mx::zeros({1, cfg.num_heads, cfg.head_dim}, mx::bfloat16);
            const Array o1 = mx::zeros({1, cfg.num_heads, cfg.head_dim}, mx::bfloat16);
            held_inputs.push_back(o0);
            held_inputs.push_back(o1);
            const std::array<Array, 2> parts{o0, o1};
            const std::array<int, 2> lens{1, 1};
            const std::array<int, 2> starts{0, 1};
            roots.push_back(woa_input_lanes_gpu(
                parts, inv_freqs, lens, starts, cfg.o_groups, cfg.rope_head_dim, cfg.swa_main_group_size));
        }
        if (rms_norm_one_simdgroup(cfg.head_dim) && cfg.swa_main_group_size <= 64) {
            for (const int width : {1, 4}) {
                const Array raw = packed_bf16_zeros(width, cfg.head_dim);
                const std::vector<int> starts(width, 0);
                for (const auto dtype : {mx::bfloat16, mx::float32}) {
                    const SwaKvNorm norm{mx::ones({cfg.head_dim}, dtype), cfg.norm_eps};
                    std::vector<PagedSwaRing> rings;
                    rings.reserve(width);
                    for (int lane = 0; lane < width; ++lane) {
                        // Hold a ring of 16-byte vectors through evaluation to warm the copy pipeline
                        // that a write takes when a snapshot or an unfinished step shares the ring.
                        rings.emplace_back(16, 1, cfg.packed_swa_bytes_per_row());
                        held_inputs.push_back(rings.back().ring_array());
                    }
                    std::vector<PagedSwaRing*> ring_ptrs;
                    for (auto& ring : rings) ring_ptrs.push_back(&ring);
                    auto outputs = swa_write_cohort_gpu(
                        raw, inv_freqs, starts, ring_ptrs, cfg.rope_head_dim, cfg.swa_main_group_size, &norm);
                    roots.push_back(std::move(outputs.front()));
                }
            }
        }
        if (sparse_attn_split_supported(cfg.num_heads, cfg.head_dim, cfg.swa_main_group_size,
                                        cfg.global_kv_group_size)) {
            // Single-session verification compiles the one-slot builds. Two rows select the narrow
            // tile and four rows the wide one. Layers without a global KV pool share one placeholder.
            constexpr int ring_rows = 64;
            const Array q = mx::zeros({1, cfg.num_heads, cfg.head_dim}, mx::bfloat16);
            const Array topk = mx::zeros({1, 64}, mx::int32);
            const auto global_page = [&] {
                return mx::zeros({ring_rows, cfg.packed_global_kv_bytes_per_row()}, mx::uint8);
            };
            for (const bool shared_global : {true, false}) {
                for (const int rows : {2, 4}) {
                    std::vector<SparseAttnLane> lanes;
                    const Array shared_page = global_page();
                    for (int lane = 0; lane < rows; ++lane) {
                        lanes.push_back({q, mx::zeros({ring_rows, cfg.packed_swa_bytes_per_row()}, mx::uint8),
                                         shared_global ? shared_page : global_page(), topk, inv_freqs,
                                         0, 1, ring_rows, 0, 0, true, !shared_global});
                    }
                    for (auto& chunk : sparse_attn_split_qk_chunks(lanes, cfg.swa_main_group_size,
                                                                   cfg.global_kv_group_size)) {
                        roots.push_back(std::move(chunk.scores));
                    }
                }
            }
        }
        if (cfg.candidate_source_layer >= 0 && cfg.candidate_block_size == 8 &&
            indexer_nax_route(mx::bfloat16, cfg.index_n_heads, cfg.index_head_dim, cfg.index_k_group_size)) {
            const int block = cfg.candidate_block_size;
            const Array keys = mx::zeros({block, cfg.packed_index_k_bytes_per_row()}, mx::uint8);
            const bool warm_rank16 = fused_cone_select_enabled() && cone_select_rank16_enabled();
            for (const int rows : {1, 2}) {
                // Use device buffers as in decode and point every candidate at block zero.
                const mx::Shape candidate_shape{rows, 8};
                const Array blocks = mx::zeros(candidate_shape, mx::int32);
                const Array mask = mx::ones(candidate_shape, mx::uint32);
                const Array iq = mx::zeros({rows, cfg.index_n_heads, cfg.index_head_dim}, mx::bfloat16);
                const Array iw = zeros_for(rows, cfg.index_n_heads);
                Array scored = warm_rank16
                    ? indexer_cone_score_nax_gpu<false, true>(iq, iw, keys, blocks, mask,
                                                              block - 1, 1, cfg.index_k_group_size)
                    : indexer_cone_score_nax_gpu<false, false>(iq, iw, keys, blocks, mask,
                                                               block - 1, 1, cfg.index_k_group_size);
                if (fused_cone_select_enabled()) {
                    roots.push_back(select_cone_slots_fused_gpu(scored, blocks, std::min(cfg.index_topk, 32)));
                } else {
                    roots.push_back(std::move(scored));
                }
            }
            if (fused_cone_select_enabled()) {
                const Array lane_blocks = mx::zeros({1, 8}, mx::int32);
                const Array lane_mask = mx::ones({1, 8}, mx::uint32);
                const std::array<Array, 2> slabs{keys, keys};
                const std::array<Array, 2> blocks_lanes{lane_blocks, lane_blocks};
                const std::array<Array, 2> mask_lanes{lane_mask, lane_mask};
                const std::array<int, 2> starts{block - 1, block - 1};
                const Array iq = mx::zeros({2, cfg.index_n_heads, cfg.index_head_dim}, mx::bfloat16);
                const Array iw = zeros_for(2, cfg.index_n_heads);
                Array scored = warm_rank16
                    ? indexer_cone_score_nax_gpu<true, true>(iq, iw, slabs[0], blocks_lanes[0], mask_lanes[0],
                                                             0, 1, cfg.index_k_group_size,
                                                             slabs, blocks_lanes, mask_lanes, starts)
                    : indexer_cone_score_nax_gpu<true, false>(iq, iw, slabs[0], blocks_lanes[0], mask_lanes[0],
                                                              0, 1, cfg.index_k_group_size,
                                                              slabs, blocks_lanes, mask_lanes, starts);
                roots.push_back(select_cone_slots_fused_gpu<true>(
                    scored, blocks_lanes[0], std::min(cfg.index_topk, 32), blocks_lanes));
            }
        }

        // Compile each Trellis geometry once. Trunk layers that qualify for
        // TrellisFoldedMoEPrimitive warm the modular folded pipeline (1 and 17 rows
        // above 32 GPU cores, or 1 and 9 rows on smaller GPUs, covering 1 to 32 rows)
        // and skip the narrow decode_union and shared-expert row buckets that folded
        // decode replaces.
        const bool has_nax = mx::metal::is_nax_available();
        const bool use_folded_hc = cfg.hc_mult == dsv41_prefill_seg::hc_post_streams;
        std::vector<uint8_t> folded_layers(static_cast<size_t>(std::max(0, cfg.num_layers)), 0);
        std::unordered_set<std::string> folded_shared_keys;
        if (has_nax && cfg.shared_experts > 0 && cfg.moe_topk > 0 &&
            use_folded_hc && trellis_moe::fold_moe_enabled()) {
            for (int layer = 0; layer < cfg.num_layers; ++layer) {
                const std::string base = model.layer_key(layer);
                const auto* bank = weights.trellis_experts(base + ".ffn.experts");
                const std::string sp = base + ".ffn.shared_experts";
                const auto* tr1 = weights.trellis_linear(sp + ".w1");
                const auto* tr3 = weights.trellis_linear(sp + ".w3");
                const auto* tr2 = weights.trellis_linear(sp + ".w2");
                if (bank && tr1 && tr3 && tr2 &&
                    trellis_moe::can_fold_shared_t6(*bank, *tr1, *tr3, *tr2, 1, cfg.moe_topk)) {
                    folded_layers[static_cast<size_t>(layer)] = 1;
                    folded_shared_keys.insert(sp + ".w1");
                    folded_shared_keys.insert(sp + ".w3");
                    folded_shared_keys.insert(sp + ".w2");
                }
            }
        }

        std::set<std::tuple<TrellisCode, int, int, int>> trellis_dense_decode_shapes;
        std::set<std::tuple<TrellisCode, int, int, int>> trellis_dense_prefill_shapes;
        constexpr std::string_view suffix = ".tq_words";
        for (const auto& [name, tensor] : weights.tensors) {
            if (tensor.ndim() != 2 || !name.ends_with(suffix)) continue;
            const std::string proj_key(name.substr(0, name.size() - suffix.size()));
            const auto* proj = weights.trellis_linear(proj_key);
            if (!proj) continue;
            const auto shape_key = std::tuple{proj->code, proj->k, proj->n, proj->rot_in};
            if (!folded_shared_keys.contains(proj_key)) {
                if (trellis_dense_decode_shapes.insert(shape_key).second) {
                    if (has_nax && trellis::nax_rows_supported(*proj)) {
                        for (const int rows : {1, 3, 6, 16}) {
                            roots.push_back(trellis::nax_rows(*proj, zeros_for(rows, proj->k)));
                        }
                    } else {
                        for (const int rows : {1, 2, 3, 4, 5, 6}) {
                            roots.push_back(trellis::dense_decode(*proj, zeros_for(rows, proj->k)));
                        }
                    }
                }
            }
            if (trellis::prefill_tile_aligned(*proj) &&
                trellis_dense_prefill_shapes.insert(shape_key).second) {
                if (has_nax) {
                    for (const int rows : {17, 33}) {
                        const auto& x = zeros_for(rows, proj->k);
                        const auto rotated = trellis::rotate(*proj, x);
                        roots.push_back(trellis::dense_prefill_nax(*proj, rotated, rows));
                        if (rows == 33) {
                            roots.push_back(trellis::dense_prefill_nax(*proj, rotated, rows, true));
                        }
                    }
                    if (proj->k == 8192 && trellis::grouped_rotate_enabled()) {
                        const Array grouped_x = mx::reshape(
                            mx::transpose(mx::reshape(zeros_for(32, 8192), {8, 32, 1024}), {1, 0, 2}),
                            {32, 8192});
                        auto rotated_g = trellis::rotate(*proj, grouped_x);
                        for (auto& out : rotated_g) roots.push_back(std::move(out));
                        if (trellis::prefill_int8_should_run(*proj)) {
                            auto quant_g = trellis::rotate_quant_g128(*proj, grouped_x);
                            for (auto& out : quant_g) roots.push_back(std::move(out));
                        }
                    }
                } else {
                    roots.push_back(trellis::dense_prefill_exact(*proj, zeros_for(25, proj->k)));
                }
            }
        }
        if (has_nax && trellis::nax_sibling_stacking_enabled()) {
            std::set<std::tuple<TrellisCode, TrellisCode, int, int, int, int, int, bool>> trellis_sibling_pair_shapes;
            auto warm_sibling_pair = [&](const TrellisLinearEntry* a, const TrellisLinearEntry* b) {
                if (!a || !b || a->k != b->k) return;
                const bool same_isign = trellis::same_input_signs(*a, *b);
                const auto key = std::tuple{a->code, b->code, a->k, a->n, b->n, a->rot_in, b->rot_in, same_isign};
                if (trellis_sibling_pair_shapes.insert(key).second) {
                    const std::array<const TrellisLinearEntry*, 2> sibs{a, b};
                    for (const int rows : {1, 3, 6, 16, 24}) {
                        auto outs = trellis::project_siblings(sibs, zeros_for(rows, a->k));
                        for (auto& out : outs) roots.push_back(std::move(out));
                    }
                }
            };
            using TripleKey = std::tuple<TrellisCode, TrellisCode, TrellisCode,
                                         int, int, int, int, int, int, int, uint8_t>;
            std::set<TripleKey> trellis_sibling_triple_shapes;
            auto warm_sibling_triple = [&](const TrellisLinearEntry* a, const TrellisLinearEntry* b,
                                           const TrellisLinearEntry* c) {
                if (!a || !b || !c || a->k != b->k || a->k != c->k) return;
                const uint8_t sign_mask =
                    static_cast<uint8_t>((trellis::same_input_signs(*a, *b) ? 1u : 0u) |
                                         (trellis::same_input_signs(*a, *c) ? 2u : 0u) |
                                         (trellis::same_input_signs(*b, *c) ? 4u : 0u));
                const auto key = TripleKey{
                    a->code, b->code, c->code, a->k,
                    a->n, b->n, c->n, a->rot_in, b->rot_in, c->rot_in,
                    sign_mask};
                if (trellis_sibling_triple_shapes.insert(key).second) {
                    const std::array<const TrellisLinearEntry*, 3> sibs{a, b, c};
                    for (const int rows : {1, 3, 6, 16, 24}) {
                        auto outs = trellis::project_siblings(sibs, zeros_for(rows, a->k));
                        for (auto& out : outs) roots.push_back(std::move(out));
                    }
                }
            };
            using QuadKey = std::tuple<TrellisCode, TrellisCode, TrellisCode, TrellisCode,
                                       int, int, int, int, int, int, int, int, int, uint8_t>;
            std::set<QuadKey> trellis_sibling_quad_shapes;
            auto warm_sibling_quad = [&](const TrellisLinearEntry* a, const TrellisLinearEntry* b,
                                         const TrellisLinearEntry* c, const TrellisLinearEntry* d) {
                if (!a || !b || !c || !d || a->k != b->k || a->k != c->k || a->k != d->k) return;
                const uint8_t sign_mask =
                    static_cast<uint8_t>((trellis::same_input_signs(*a, *b) ? 1u : 0u) |
                                         (trellis::same_input_signs(*a, *c) ? 2u : 0u) |
                                         (trellis::same_input_signs(*a, *d) ? 4u : 0u) |
                                         (trellis::same_input_signs(*b, *c) ? 8u : 0u) |
                                         (trellis::same_input_signs(*b, *d) ? 16u : 0u) |
                                         (trellis::same_input_signs(*c, *d) ? 32u : 0u));
                const auto key = QuadKey{
                    a->code, b->code, c->code, d->code, a->k,
                    a->n, b->n, c->n, d->n, a->rot_in, b->rot_in, c->rot_in, d->rot_in,
                    sign_mask};
                if (trellis_sibling_quad_shapes.insert(key).second) {
                    const std::array<const TrellisLinearEntry*, 4> sibs{a, b, c, d};
                    for (const int rows : {1, 3, 6, 16, 24}) {
                        auto outs = trellis::project_siblings(sibs, zeros_for(rows, a->k));
                        for (auto& out : outs) roots.push_back(std::move(out));
                    }
                }
            };
            for (int layer = 0; layer < cfg.num_layers; ++layer) {
                const std::string ap = model.layer_key(layer) + ".attn";
                const auto* wq_a_tr = weights.trellis_linear(ap + ".wq_a");
                const auto* wkv_tr = weights.trellis_linear(ap + ".wkv");
                warm_sibling_pair(wq_a_tr, wkv_tr);
                if (cfg.compress_ratio(layer) > 0 && cfg.is_index_source(layer)) {
                    warm_sibling_pair(weights.trellis_linear(ap + ".wq_b"),
                                      weights.trellis_linear(ap + ".indexer.wq_b"));
                }
                if (cfg.compress_ratio(layer) == 2 && cfg.is_kv_source(layer)) {
                    const auto* comp_wkv_tr = weights.trellis_linear(ap + ".compressor.wkv");
                    const auto* comp_wgate_tr = weights.trellis_linear(ap + ".compressor.wgate");
                    warm_sibling_pair(comp_wkv_tr, comp_wgate_tr);
                    warm_sibling_quad(wq_a_tr, wkv_tr, comp_wkv_tr, comp_wgate_tr);
                } else if (cfg.compress_ratio(layer) == 1 && cfg.is_kv_source(layer) &&
                           owner_ratio1_siblings_enabled()) {
                    const auto* comp_wkv_tr = weights.trellis_linear(ap + ".compressor.wkv");
                    warm_sibling_triple(wq_a_tr, wkv_tr, comp_wkv_tr);
                }
            }
            if (cfg.has_dspark()) {
                for (int s = 0; s < cfg.dspark_num_stages; ++s) {
                    const std::string ap = model.key("mtp." + std::to_string(s)) + ".attn";
                    warm_sibling_pair(weights.trellis_linear(ap + ".wq_a"),
                                      weights.trellis_linear(ap + ".wkv"));
                }
            }
        }
        if (has_nax && (cfg.q_lora_rank == 1536 || cfg.q_lora_rank == 1280)) {
            std::set<std::tuple<mx::Dtype, bool, int, int>> warmed_q_norm_rot512;
            std::set<std::tuple<mx::Dtype, TrellisCode, int, int, int, int>> warmed_narrow_q_norm_rot512;
            for (int layer = 0; layer < cfg.num_layers; ++layer) {
                const std::string ap = model.layer_key(layer) + ".attn";
                const auto* wq_b_tr = weights.trellis_linear(ap + ".wq_b");
                if (!wq_b_tr) continue;
                const bool is_idx = cfg.compress_ratio(layer) > 0 && cfg.is_index_source(layer);
                const auto* idx_wq_b_tr = is_idx ? weights.trellis_linear(ap + ".indexer.wq_b") : nullptr;
                const bool need_normed_fallback =
                    is_idx && (idx_wq_b_tr == nullptr || !trellis::same_input_signs(*wq_b_tr, *idx_wq_b_tr));
                const Array& q_norm_w = weights.get(ap + ".q_norm.weight");
                auto warm_q_norm_rot512 = [&](int rows) {
                    if (auto fused = trellis::try_rms_norm_project_512(
                            wq_b_tr, idx_wq_b_tr, zeros_for(rows, wq_b_tr->k), q_norm_w, cfg.norm_eps,
                            is_idx && idx_wq_b_tr == nullptr)) {
                        if (fused->normed) roots.push_back(std::move(*fused->normed));
                        roots.push_back(std::move(fused->primary));
                        if (fused->sibling) roots.push_back(std::move(*fused->sibling));
                    }
                };
                const bool supported_rot = (wq_b_tr->rot_in == 512 || wq_b_tr->rot_in == 256);
                if (idx_wq_b_tr && supported_rot && q_norm_w.size() >= 8 &&
                    wq_b_tr->code == idx_wq_b_tr->code &&
                    trellis::same_input_signs(*wq_b_tr, *idx_wq_b_tr) &&
                    warmed_narrow_q_norm_rot512.emplace(q_norm_w.dtype(), wq_b_tr->code,
                                                       wq_b_tr->k, wq_b_tr->rot_in,
                                                       wq_b_tr->n, idx_wq_b_tr->n).second) {
                    if (wq_b_tr->rot_in == 256) {
                        for (int rows : {6, 16}) warm_q_norm_rot512(rows);
                    } else {
                        for (int rows : {1, 3, 6, 16}) warm_q_norm_rot512(rows);
                    }
                }
                if (supported_rot &&
                    warmed_q_norm_rot512.emplace(q_norm_w.dtype(), need_normed_fallback,
                                                 wq_b_tr->k, wq_b_tr->rot_in).second) {
                    for (int rows : {16, 24, 33}) warm_q_norm_rot512(rows);
                }
            }
        }
        if (has_nax && cfg.shared_experts > 0) {
            std::set<std::tuple<TrellisCode, int, int, int, bool>> trellis_paired_shapes;
            auto warm_paired_shared = [&](const std::string& base) {
                const std::string sp = base + ".ffn.shared_experts";
                const auto* tr1 = weights.trellis_linear(sp + ".w1");
                const auto* tr3 = weights.trellis_linear(sp + ".w3");
                if (!tr1 || !tr3) return;
                const auto key = std::tuple{tr1->code, tr1->k, tr1->n, tr1->rot_in,
                                            trellis::same_input_signs(*tr1, *tr3)};
                if (trellis_paired_shapes.insert(key).second) {
                    for (const int rows : {1, 3, 6, 16}) {
                        if (auto out = trellis::project_paired_swiglu(
                                *tr1, *tr3, zeros_for(rows, tr1->k), cfg.swiglu_limit)) {
                            roots.push_back(std::move(*out));
                        }
                    }
                }
            };
            for (int layer = 0; layer < cfg.num_layers; ++layer) {
                if (!folded_layers[static_cast<size_t>(layer)]) {
                    warm_paired_shared(model.layer_key(layer));
                }
            }
            if (cfg.has_dspark()) {
                for (int s = 0; s < cfg.dspark_num_stages; ++s) {
                    warm_paired_shared(model.key("mtp." + std::to_string(s)));
                }
            }
        }
        std::set<std::tuple<TrellisCode, TrellisCode, int, int, int, int, bool>> trellis_moe_narrow_shapes;
        std::set<std::tuple<TrellisCode, TrellisCode, int, int, int, int, bool>> trellis_moe_wide_shapes;
        for (int layer = 0; layer < cfg.num_layers; ++layer) {
            const auto* bank = weights.trellis_experts(model.layer_key(layer) + ".ffn.experts");
            if (!bank) continue;
            const auto bank_shape = std::tuple{
                bank->gu.code, bank->dn.code, bank->hidden, bank->inter,
                bank->rot_gu, bank->rot_dn, bank->shared_gu_isign};
            if (!folded_layers[static_cast<size_t>(layer)]) {
                if (trellis_moe_narrow_shapes.insert(bank_shape).second) {
                    if (has_nax) {
                        for (const int rows : {1, 2, 9}) {
                            roots.push_back(trellis_moe::trellis_moe_decode_union(
                                *bank, zeros_for(rows, bank->hidden), idx_for(rows, cfg.moe_topk),
                                sw_for(rows, cfg.moe_topk), cfg.swiglu_limit));
                        }
                    } else {
                        roots.push_back(trellis_moe::trellis_moe_decode_union(
                            *bank, zeros_for(1, bank->hidden), idx_for(1, cfg.moe_topk),
                            sw_for(1, cfg.moe_topk), cfg.swiglu_limit));
                    }
                }
            }
            if (trellis_moe_wide_shapes.insert(bank_shape).second) {
                if (has_nax) {
                    const int wide_rows = trellis_moe::union_split_max_rows + 1;
                    roots.push_back(trellis_moe::trellis_moe_decode_union(
                        *bank, zeros_for(wide_rows, bank->hidden), idx_for(wide_rows, cfg.moe_topk),
                        sw_for(wide_rows, cfg.moe_topk), cfg.swiglu_limit));
                }
                if (trellis::prefill_tile_aligned(bank->gu) &&
                    trellis::prefill_tile_aligned(bank->dn)) {
                    roots.push_back(trellis_moe::forward_routed(
                        *bank, zeros_for(33, bank->hidden), idx_for(33, cfg.moe_topk),
                        sw_for(33, cfg.moe_topk), cfg.swiglu_limit));
                }
            }
        }
        if (!folded_shared_keys.empty()) {
            using FoldedShapeKey = std::tuple<TrellisCode, TrellisCode, int, int, int, int, int,
                                              int, int, int, int, bool, bool, bool, bool>;
            std::set<FoldedShapeKey> trellis_folded_shapes;
            for (int layer = 0; layer < cfg.num_layers; ++layer) {
                if (!folded_layers[static_cast<size_t>(layer)]) continue;
                const std::string base = model.layer_key(layer);
                const auto* bank = weights.trellis_experts(base + ".ffn.experts");
                const std::string sp = base + ".ffn.shared_experts";
                const auto* tr1 = weights.trellis_linear(sp + ".w1");
                const auto* tr3 = weights.trellis_linear(sp + ".w3");
                const auto* tr2 = weights.trellis_linear(sp + ".w2");
                const bool same_sh13 = trellis::same_input_signs(*tr1, *tr3);
                if (!trellis_folded_shapes.emplace(
                        bank->gu.code, bank->dn.code, bank->hidden, bank->inter, tr1->n,
                        bank->num_experts, cfg.moe_topk, bank->rot_gu, bank->rot_dn,
                        tr1->rot_in, tr2->rot_in, bank->gu.grouped_words, bank->dn.grouped_words,
                        bank->shared_gu_isign, same_sh13).second) {
                    continue;
                }
                auto warm_rows = [&](int rows) {
                    Array residual = mx::reshape(packed_bf16_zeros(rows * 4, bank->hidden),
                                                 {rows, 4, bank->hidden});
                    Array post_vec = mx::contiguous(mx::zeros({rows, 4}, mx::float32));
                    Array comb = mx::contiguous(mx::zeros({rows, 4, 4}, mx::float32));
                    const trellis_moe::FoldedHcInput hc_in{&residual, &post_vec, &comb};
                    if (auto out = trellis_moe::try_forward_folded_t6(
                            *bank, *tr1, *tr3, *tr2, zeros_for(rows, bank->hidden),
                            idx_for(rows, cfg.moe_topk), sw_for(rows, cfg.moe_topk),
                            cfg.swiglu_limit, &hc_in)) {
                        roots.push_back(std::move(*out));
                    }
                };
                warm_rows(1);
                if (trellis_moe::folded_split_plan(*bank, 9) != trellis_moe::folded_split_plan(*bank, 1)) {
                    warm_rows(9);
                }
                if (trellis_moe::folded_split_plan(*bank, 17) != trellis_moe::folded_split_plan(*bank, 9)) {
                    warm_rows(17);
                }
            }
        }
        const DecodePrewarmStats stats{
            affine_shapes.size(),
            shared_shapes.size(),
            roots.size(),
        };
        if (!roots.empty()) {
            mx::eval(roots);
            clear_temps();
            prewarm_long_indexer(cfg);
            {
                std::vector<Array> helper_roots;
                if (swa_rope_pack_fp8_stitch_enabled() && swa_rope_pack_fp8_enabled() &&
                    cfg.head_dim >= 32 && (cfg.head_dim % 32) == 0 &&
                    cfg.rope_head_dim > 0 && (cfg.rope_head_dim % 4) == 0 &&
                    cfg.rope_head_dim <= cfg.head_dim && cfg.swa_main_group_size == 32) {
                    const Array stitch_freqs = mx::zeros({std::max(8, cfg.rope_head_dim / 2)}, mx::float32);
                    const Array wkv_stitch = mx::zeros({1, cfg.head_dim}, mx::bfloat16);
                    const Array ring_stitch = mx::zeros({2, cfg.packed_swa_bytes_per_row()}, mx::uint8);
                    helper_roots.push_back(swa_rope_pack_fp8_stitch_gpu(
                        wkv_stitch, ring_stitch, stitch_freqs, 1, 1, cfg.rope_head_dim, 1, 1, 2,
                        cfg.swa_main_group_size));
                }
                if (cone_gather_enabled() && cfg.hc_mult > 0 && cfg.hidden_size > 0) {
                    const int warm_cap = std::max(2, (8 + cfg.hc_mult - 1) / cfg.hc_mult);
                    const Array h_ring = mx::zeros({warm_cap, cfg.hc_mult, cfg.hidden_size}, mx::bfloat16);
                    const Array pre_ring = mx::zeros({warm_cap, cfg.hc_mult}, mx::float32);
                    auto [gh, gp] = cone_gather_midpoint_lanes_gpu(
                        {&h_ring, &h_ring}, {&pre_ring, &pre_ring}, {1, 1},
                        {warm_cap, warm_cap}, {warm_cap, warm_cap},
                        cfg.hc_mult, cfg.hidden_size);
                    auto [ch, cp] = cone_compact_spans_gpu(gh, gp, {1, warm_cap + 1}, {1, 1});
                    helper_roots.push_back(std::move(ch));
                    helper_roots.push_back(std::move(cp));
                }
                if (!helper_roots.empty()) {
                    mx::eval(helper_roots);
                }
            }
            mx::synchronize();
            mx::clear_cache();
        } else {
            clear_temps();
        }
        return stats;
    } catch (const std::exception& error) {
        clear_temps();
        try {
            mx::synchronize();
            mx::clear_cache();
        } catch (...) {
        }
        std::fprintf(stderr, "vesperforge: DeepSeek decode prewarm failed: %s\n", error.what());
        return {};
    }
}

size_t prewarm_request(const Model& model, bool use_cone, std::optional<EngramTableFormat> engram_table,
                       int dspark_batch_k) {
    const auto& cfg = model.config;
    // The prompt passes the attention window, gives ratio-2 indexers 256 visible keys
    // and reaches the long dense prefill tiles, so the paths a real prompt takes compile here.
    constexpr int prompt_rows = 1040;
    // Each verify step commits at most one row, so the session grows by under 32 rows.
    constexpr int decode_slack = 4 * MAX_SINGLE_VERIFY_ROWS;
    if (!decode_prewarm_enabled() || mx::default_device() != mx::Device::gpu || cfg.vocab_size < 2 ||
        cfg.prefill_chunk_rows <= 0 || cfg.max_position_embeddings < prompt_rows + decode_slack) {
        return 0;
    }
    const RestoreRequestCalls restore;
    const PauseProcessCounters pause_process_counters;
    const auto token = [&](int i) { return static_cast<int32_t>(1 + i % (cfg.vocab_size - 1)); };
    const bool warm_engram = engram_table && !cfg.engram_layers.empty();
    const auto scratch_engram = [&](int rows) {
        const int width = cfg.engram_n_cols * cfg.engram_head_dim;
        if (engram_table->affine_bits > 0) {
            const mx::Shape groups{rows, width / engram_table->affine_group_size};
            return EngramLayerInput{
                .token_mask = mx::ones({rows}, mx::bool_),
                .affine_weights = mx::zeros({rows, width * engram_table->affine_bits / 32}, mx::uint32),
                .affine_scales = mx::ones(groups, mx::bfloat16),
                .affine_biases = mx::zeros(groups, mx::bfloat16),
                .affine_bits = engram_table->affine_bits,
                .affine_group_size = engram_table->affine_group_size,
            };
        }
        return EngramLayerInput{
            .fp8_weights = mx::zeros({rows, width}, mx::uint8),
            .ue8m0_scales = mx::full({rows, width / 32}, Array(127), mx::uint8),
            .token_mask = mx::ones({rows}, mx::bool_),
        };
    };
    const auto engram_for_rows = [&](int rows) -> EngramBatchInput {
        if (!warm_engram) return {};
        return {{}, [input = scratch_engram(rows)](int, int, std::span<const size_t>)
                         -> std::optional<EngramLayerInput> { return input; }, {}};
    };
    size_t steps = 0;
    try {
        if (warm_engram) {
            // The unpack and merge kernels use a runtime row count. Use a small
            // aligned matrix for the prefill projection without reading a table.
            constexpr int rows = 32;
            const auto input = scratch_engram(rows);
            const auto h = mx::zeros({rows, cfg.hc_mult, cfg.hidden_size}, mx::bfloat16);
            for (int layer : cfg.engram_layers) {
                mx::eval(apply_engram(h, input, model.weights, model.layer_key(layer), cfg));
            }
        }
        {
            Session session(cfg, prompt_rows + decode_slack);
            // Keep the scratch request out of the phase profile records.
            session.profiling = false;
            std::vector<Session*> lanes{&session};
            const auto prefill_plan = mx::metal::is_nax_available() ? vf::precision::c_ds41_prefill
                                                                    : vf::precision::exact;
            // Follow the model's chunk grid as a real prompt does.
            for (int start = 0; start < prompt_rows; start += cfg.prefill_chunk_rows) {
                const int rows = std::min(cfg.prefill_chunk_rows, prompt_rows - start);
                const bool last = start + rows == prompt_rows;
                std::vector<int32_t> chunk(static_cast<size_t>(rows));
                for (int i = 0; i < rows; ++i) chunk[static_cast<size_t>(i)] = token((start + i) * 7919);
                const std::vector<PrefillSegment> segments{
                    PrefillSegment{.tokens = std::move(chunk), .flush_cone = last, .emit_logits = last}};
                std::vector<Array> logits;
                forward_prefill_cohort(model, lanes, segments, nullptr, prefill_plan, use_cone, logits);
                mx::eval(logits);
            }
            const uint32_t anchor = 1;
            if (cfg.has_dspark()) {
                for (int drafts = 1; drafts <= cfg.dspark_block_size; ++drafts) {
                    (void)forward_dspark_propose(model, session, anchor, drafts, 0.0f,
                                                 drafts > 1, false, true);
                    ++steps;
                }
                // A batch drafts the rows of every lane in one pass and shares COPY_BATCH_ROWS with
                // the anchors, so warm the row totals above one block and each lane count.
                const int batch_k = std::min(dspark_batch_k, cfg.dspark_block_size);
                int warm_rows = cfg.dspark_block_size;
                for (int width = 2; batch_k > 0 && width <= static_cast<int>(MAX_PREFILL_LANES); ++width) {
                    const int most = std::min(width * batch_k, COPY_BATCH_ROWS - width);
                    for (int rows = std::min(warm_rows + 1, most); rows <= most; ++rows) {
                        std::vector<DsparkProposeLane> batch;
                        for (int lane = 0; lane < width; ++lane) {
                            batch.push_back({&session, anchor, rows / width + (lane < rows % width ? 1 : 0)});
                        }
                        (void)forward_dspark_propose_batch(model, batch, 0.0f, true, false, true);
                        ++steps;
                    }
                    warm_rows = std::max(warm_rows, most);
                }
            }
            Array decode_logits(0.0f);
            const auto decode_engram = engram_for_rows(1);
            forward_decode_batch(model, lanes, {static_cast<int32_t>(anchor)}, nullptr,
                                 warm_engram ? &decode_engram : nullptr,
                                 vf::precision::exact, decode_logits);
            mx::eval(decode_logits);
            ++steps;
            for (int rows = 1; rows <= MAX_SINGLE_VERIFY_ROWS; ++rows) {
                std::vector<int32_t> tokens(static_cast<size_t>(rows));
                for (int i = 0; i < rows; ++i) tokens[static_cast<size_t>(i)] = token(1 + i);
                const auto verify_engram = engram_for_rows(rows);
                (void)forward_verify_step(model, session, tokens, nullptr,
                                          warm_engram ? &verify_engram : nullptr,
                                          vf::precision::exact, 1);
                ++steps;
            }
            if (cfg.has_dspark()) {
                // Verification above keeps one row to bound the scratch session.
                // An accepted draft can commit more rows to the DSpark rings.
                for (int rows = 2; rows <= MAX_SINGLE_VERIFY_ROWS; ++rows) {
                    const std::vector<Array> taps(cfg.dspark_target_layer_ids.size(),
                                                  mx::zeros({rows, cfg.hidden_size}, mx::bfloat16));
                    inject_dspark_context_kv(model.weights, model.prefix, cfg, session,
                                             taps, session.cursor, true);
                }
                if (dspark_batch_attn_enabled() && mx::default_device() == mx::Device::gpu &&
                    mx::metal::is_available()) {
                    const Array inv_freqs = dspark_inv_freqs_gpu(cfg);
                    // Warm both constant (<8 int32) and device (>=8 int32) row_info bindings.
                    for (const int span_rows : {2, 4}) {
                        const Array kv = mx::zeros({span_rows, cfg.head_dim}, mx::bfloat16);
                        const Array row_info = mx::zeros({span_rows, 2}, mx::int32);
                        mx::eval(dspark_kv_rope_act_quant_spans_gpu(
                            kv, inv_freqs, row_info, cfg.rope_head_dim, cfg.swa_main_group_size));
                    }
                }
                std::vector<Array> rings;
                for (const auto& ring : session.dspark_rings) rings.push_back(ring.ring_array());
                mx::eval(rings);
            }
        }
        mx::synchronize();
        mx::clear_cache();
        return steps;
    } catch (const std::exception& error) {
        try {
            mx::synchronize();
        } catch (...) {
        }
        try {
            mx::clear_cache();
        } catch (...) {
        }
        std::fprintf(stderr, "vesperforge: DeepSeek request prewarm failed: %s\n", error.what());
        return 0;
    }
}

}  // namespace vf::dsv41

namespace {

// C ABI shared with DeepSeek41Geometry in the checkpoint loader.
struct DeepSeek41Geometry {
    uint32_t num_layers;
    uint32_t q_heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t rope_head_dim;
    uint32_t hidden_size;
    uint32_t q_lora_rank;
    uint32_t o_lora_rank;
    uint32_t o_groups;
    uint32_t num_experts;
    uint32_t topk;
    uint32_t moe_intermediate;
    uint32_t shared_experts;
    uint32_t swa_window;
    uint32_t swa_ring_rows;
    uint32_t swa_row_bytes;
    uint32_t slab_row_bytes;
    uint32_t ratio1_owners;
    uint32_t ratio2_owners;
    uint32_t hc_mult;
    uint32_t hc_sinkhorn_iters;
    uint32_t index_heads;
    uint32_t index_head_dim;
    uint32_t index_topk;
    uint32_t candidate_source_layer;
    uint32_t candidate_topk_blocks;
    uint32_t candidate_block_size;
    uint32_t cone_tail_rows;
    uint32_t prefill_chunk_rows;
    uint32_t engram_cols;
    uint32_t engram_head_dim;
    uint32_t beta_fast;
    uint32_t beta_slow;
    std::array<uint32_t, 4> kv_sources;
    std::array<uint32_t, 8> index_sources;
    std::array<uint32_t, 40> compress_ratios;
};

}  // namespace

extern "C" bool vf_dsv41_geometry(int32_t layers, DeepSeek41Geometry* out) noexcept {
    try {
        const auto cfg = vf::dsv41::Config::checkpoint(layers);
        const auto ratio1 = std::count_if(cfg.kv_sources.begin(), cfg.kv_sources.end(),
                                         [&](int layer) { return cfg.compress_ratio(layer) == 1; });
        const auto ratio2 = cfg.kv_sources.size() - ratio1;
        *out = {
            .num_layers = static_cast<uint32_t>(cfg.num_layers),
            .q_heads = static_cast<uint32_t>(cfg.num_heads),
            .kv_heads = static_cast<uint32_t>(cfg.num_kv_heads),
            .head_dim = static_cast<uint32_t>(cfg.head_dim),
            .rope_head_dim = static_cast<uint32_t>(cfg.rope_head_dim),
            .hidden_size = static_cast<uint32_t>(cfg.hidden_size),
            .q_lora_rank = static_cast<uint32_t>(cfg.q_lora_rank),
            .o_lora_rank = static_cast<uint32_t>(cfg.o_lora_rank),
            .o_groups = static_cast<uint32_t>(cfg.o_groups),
            .num_experts = static_cast<uint32_t>(cfg.moe_experts),
            .topk = static_cast<uint32_t>(cfg.moe_topk),
            .moe_intermediate = static_cast<uint32_t>(cfg.moe_inter_dim),
            .shared_experts = static_cast<uint32_t>(cfg.shared_experts),
            .swa_window = static_cast<uint32_t>(cfg.window_size),
            .swa_ring_rows = static_cast<uint32_t>(cfg.swa_ring_size),
            .swa_row_bytes = static_cast<uint32_t>(cfg.packed_swa_bytes_per_row()),
            .slab_row_bytes = static_cast<uint32_t>(cfg.packed_global_kv_bytes_per_row() + cfg.packed_index_k_bytes_per_row()),
            .ratio1_owners = static_cast<uint32_t>(ratio1),
            .ratio2_owners = static_cast<uint32_t>(ratio2),
            .hc_mult = static_cast<uint32_t>(cfg.hc_mult),
            .hc_sinkhorn_iters = static_cast<uint32_t>(cfg.hc_sinkhorn_iters),
            .index_heads = static_cast<uint32_t>(cfg.index_n_heads),
            .index_head_dim = static_cast<uint32_t>(cfg.index_head_dim),
            .index_topk = static_cast<uint32_t>(cfg.index_topk),
            .candidate_source_layer = static_cast<uint32_t>(cfg.candidate_source_layer),
            .candidate_topk_blocks = static_cast<uint32_t>(cfg.candidate_topk_blocks),
            .candidate_block_size = static_cast<uint32_t>(cfg.candidate_block_size),
            .cone_tail_rows = static_cast<uint32_t>(cfg.cone_rows),
            .prefill_chunk_rows = static_cast<uint32_t>(cfg.prefill_chunk_rows),
            .engram_cols = static_cast<uint32_t>(cfg.engram_n_cols),
            .engram_head_dim = static_cast<uint32_t>(cfg.engram_head_dim),
            .beta_fast = static_cast<uint32_t>(cfg.beta_fast),
            .beta_slow = static_cast<uint32_t>(cfg.beta_slow),
            .kv_sources = {},
            .index_sources = {},
            .compress_ratios = {},
        };
        std::copy(cfg.kv_sources.begin(), cfg.kv_sources.end(), out->kv_sources.begin());
        std::copy(cfg.index_sources.begin(), cfg.index_sources.end(), out->index_sources.begin());
        std::copy(cfg.compress_ratios.begin(), cfg.compress_ratios.end(), out->compress_ratios.begin());
        return true;
    } catch (...) {
        return false;
    }
}
