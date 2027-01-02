#include "bailing_load.hpp"
#include "inkling2.hpp"
#include "history_copy.hpp"
#include "ernie55.hpp"
#include "nemochonk.hpp"
#include "deepseek41.hpp"
#include "deepseek41_block.hpp"
#include "deepseek41_calib.hpp"
#include "deepseek41_quant.hpp"
#include "dsv41_prefill_seg.hpp"
#include "cohort_types.hpp"
#include "flash_geometry.hpp"
#include "flash_batch_attention.hpp"
#include "flash_hc_bulk.hpp"
#include "flash_hc_v2.hpp"
#include "flash_prefill_pipeline.hpp"
#include "text_weights.hpp"
#include "gguf_repack.hpp"
#include "flash_decode_moe.hpp"
#include "oqh_fwht.hpp"
#include "text_readout.hpp"
#include "sampling_readout.hpp"
#include "attention.hpp"
#include "flash_prefill_moe.hpp"
#include "flash_prefill_seg.hpp"
#include "ple.hpp"
#include "qwen35_decode_eval.hpp"
#include "qwen27_mtp.hpp"
#include "flash_mtp.hpp"
#include "flash_dflash2.hpp"
#include "inkling2_dflash2.hpp"
#include "qwen27_dflash2.hpp"
#include "glm_batch.hpp"
#include "glm_mtp.hpp"
#include "glm_mmap_embed.hpp"
#include "glm_cohort_prefill.hpp"
#include "glm_batch_mtp.hpp"
#include "vision.h"
#include "mlx/config.h"
#include "mlx/io/load.h"
#include "flash_decode_eval.hpp"
#include "precision.hpp"
#include "session_transaction.hpp"
#include "ernie55_snapshot.hpp"
#include "nemochonk_snapshot.hpp"
#include "session_snapshot.hpp"
#include "plan_compare.hpp"
#include "pinned_fd_reader.hpp"
#include "stream_sync.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fcntl.h>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/sysctl.h>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace vf {
namespace {
// Widths come from `Model::flash_geom` (Flash-Next 80B by default, Qwen4-35B-A3B: hidden
// 2048, 256 experts); the trunk helpers read widths from tensor shapes.
constexpr int streams = 4;
constexpr int vocabulary = 248320;
constexpr int experts = 512;
constexpr auto embedding_name = "language_model.model.embed_tokens";
constexpr auto mixer_name = "language_model.model.hyper_connection_mixer";
constexpr auto head_name = "language_model.lm_head";

thread_local uint64_t flash_prefill_layer_evals = 0;
thread_local uint64_t qwen27_prefill_async_submissions = 0;
using PrefillClock = std::chrono::steady_clock;
// Singleton calls, trunk time, readout time, cohorts, terminal cohorts, cohort trunk and readout.
thread_local std::array<uint64_t, 7> qwen27_prefill_phases{};
thread_local std::vector<std::span<const uint32_t>> g_ple_prefill_lookahead;

uint64_t elapsed_ns(PrefillClock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(PrefillClock::now() - start).count();
}

// Set VESPERFORGE_SKIP_DECODE_PREWARM=1 to skip load-time decode prewarm.
bool skip_decode_prewarm() {
    const char* env = std::getenv("VESPERFORGE_SKIP_DECODE_PREWARM");
    return env && std::string_view(env) == "1";
}

// Set VESPERFORGE_LOAD_PREWARM_OVERLAP=0 to run load-time decode prewarm serially at finish.
bool overlap_decode_prewarm_enabled() {
    if (mx::default_device() != mx::Device::gpu || skip_decode_prewarm()) {
        return false;
    }
    const char* env = std::getenv("VESPERFORGE_LOAD_PREWARM_OVERLAP");
    return !env || std::string_view(env) != "0";
}

struct LoadPrewarm {
    std::thread worker;
    bool launched = false;
    std::atomic<bool> completed{false};

    template <typename Fn>
    void start(Fn&& fn) {
        join();
        launched = false;
        completed.store(false, std::memory_order_relaxed);
        try {
            worker = std::thread([this, task = std::forward<Fn>(fn)]() noexcept {
                struct ClearStreams {
                    ~ClearStreams() {
                        try {
                            vf::clear_thread_streams();
                        } catch (...) {
                        }
                    }
                } const clear_streams;
                try {
                    const auto gpu_stream = vf::mx::default_stream(vf::mx::Device::gpu);
                    vf::mx::StreamContext stream_ctx(gpu_stream);
                    vf::track_default_gpu_stream();
                    task();
                    completed.store(true, std::memory_order_release);
                } catch (const std::exception& error) {
                    std::fprintf(stderr, "vesperforge: load-time decode prewarm failed: %s\n",
                                 error.what());
                } catch (...) {
                    std::fprintf(stderr, "vesperforge: load-time decode prewarm failed\n");
                }
            });
            launched = true;
        } catch (const std::exception& error) {
            std::fprintf(stderr, "vesperforge: load-time decode prewarm thread unavailable: %s\n",
                         error.what());
        }
    }

    void join() noexcept {
        if (worker.joinable()) {
            try {
                worker.join();
            } catch (const std::system_error& error) {
                std::fprintf(stderr, "vesperforge: load-time decode prewarm join failed: %s\n",
                             error.what());
            }
        }
    }

    ~LoadPrewarm() {
        join();
    }
};

// Keep the qualified FP32 selector arithmetic through GPU graph encoding unless MLX TF32
// was set explicitly (Rust routing).
void glm_exact_fp32_scope(std::optional<mx::config::ScopedUpdate>& scope) {
    if (precision::current().routing.tf32 == precision::Override::automatic) {
        scope.emplace(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    }
}

int qwen_prefill_eval_group(size_t layers, const char* fallback) {
    const auto* setting = std::getenv("VESPERFORGE_QWEN27_PREFILL_EVAL_GROUP");
    return qwen35::decode_eval_group(setting ? setting : fallback, layers);
}


struct Layer {
    std::string prefix;
    bool linear;
    bool has_ple;
};

struct DeepSeekEngramLane {
    const int32_t* tokens;
    size_t rows;
    const int32_t* history;
    const uint8_t* history_image;
    const uint32_t* next_tokens = nullptr;
    size_t next_rows = 0;
};

using DeepSeekEngramRead = bool (*)(const void*, uint32_t, const DeepSeekEngramLane*,
                                  size_t, bool, uint8_t*, uint8_t*, uint8_t*, uint8_t*, char*, size_t);
using DeepSeekEngramPrefetch = void (*)(const void*, uint32_t table, const DeepSeekEngramLane*, size_t, bool);

struct Model {
    mutable Weights weights;
    std::optional<dsv41::Model> deepseek;
    std::optional<bailing::BailingModel> bailing;
    std::optional<inkling2::Inkling2Model> inkling2;
    inkling2::SnapshotIdentity inkling2_identity;
    bool inkling2_finished = false;
    std::optional<ernie55::Ernie55Model> ernie55;
    bool ernie55_finished = false;
    std::optional<nemochonk::NemoChonkModel> nemochonk;
    bool nemochonk_finished = false;
    bailing::LatentKvMode bailing_kv_mode = bailing::LatentKvMode::bf16;
    bailing::SnapshotIdentity bailing_identity;
    ernie55::SnapshotIdentity ernie55_identity{};
    nemochonk::SnapshotIdentity nemochonk_identity{};
    int bailing_shared_size = 0;
    bool bailing_finished = false;
    const void* deepseek_reader = nullptr;
    DeepSeekEngramRead deepseek_read = nullptr;
    DeepSeekEngramPrefetch deepseek_prefetch = nullptr;
    uint32_t deepseek_engram_bits = 0;
    uint32_t deepseek_engram_group_size = 0;
    bool deepseek_cone = false;
    int32_t deepseek_image_token = -1;
    dsv41::SnapshotIdentity deepseek_identity;
    std::vector<ple_detail::MappedSource> ple_by_layer;
    std::vector<ple_detail::MappedSource> ple_standby_by_layer;
    glm_mmap_embed::Source glm_embedding;
    glm_mmap_embed::Source glm_embedding_standby;
    std::vector<Layer> layers;
    uint32_t eos;
    int top_k;
    size_t max_context = std::numeric_limits<int>::max();
    bool normalize_top_k;
    attention_detail::RotaryEmbedding rotary;
    bool dense_27b;
    FlashGeometry flash_geom{};
    bool prefill_gate_up = false;
    bool scoped_batch_defaults = false;
    // Exact-preserving kernel routes parsed by Rust from the environment.
    precision::Routing routing{};
    // Load and check the MTP head: `language_model.mtp.*` (Dense Qwen) or `mtp.*` (Flash).
    bool mtp_requested = false;
    int mtp_norm_repairs = 0;
    // Flash head geometry from config.json (`mtp_num_experts{,_per_tok}`) and its tensor names.
    int flash_mtp_experts = experts;
    int flash_mtp_top_k = 0;
    bool flash_draft_head_allowed = false;
    std::optional<flash_mtp::Layout> flash_mtp;
    std::shared_ptr<const dflash2::DFlash2Model> dflash2_model;
    std::vector<Qwen27DFlash2Driver::Layer> dflash2_qwen27_layers;
    mutable std::once_flag dflash2_affine_nax_once;
    mutable bool dflash2_affine_nax_ready = false;

    bool has_flash_dflash2_nax_projections() const {
        if (layers.empty() || !weights.ensure_nax_verify_qmv_ready()) return false;
        bool eligible = false;
        const auto accepts = [&](const std::string& prefix) {
            if (!weights.has(prefix + ".scales")) return true;
            const auto params = weights.quant(prefix);
            if (!nax_verify_qmv::supported_bits(params.bits) || weights.mode(prefix) != QuantMode::affine) {
                return false;
            }
            const auto& weight = weights.get(prefix + ".weight");
            const auto& scales = weights.get(prefix + ".scales");
            eligible |= weights.has(prefix + ".biases") &&
                nax_verify_qmv::supported_weights(weight, scales, weights.get(prefix + ".biases"),
                                                  params.group_size, params.bits) &&
                weights.nax_finite_affine_scales.contains(scales.id());
            return true;
        };
        if (!accepts(head_name)) return false;
        for (const auto& layer : layers) {
            if (layer.linear) {
                for (const char* suffix : {".linear_attn.in_proj_qkvz", ".linear_attn.in_proj_qkv",
                                           ".linear_attn.in_proj_z", ".linear_attn.in_proj_a",
                                           ".linear_attn.in_proj_b", ".linear_attn.out_proj"}) {
                    if (!accepts(layer.prefix + suffix)) return false;
                }
            } else {
                for (const char* suffix : {".self_attn.q_proj", ".self_attn.k_proj",
                                           ".self_attn.v_proj", ".self_attn.o_proj",
                                           ".self_attn.indexer.index_qk_proj"}) {
                    if (!accepts(layer.prefix + suffix)) return false;
                }
            }
            if (layer.has_ple) {
                for (const char* suffix : {".ple.key_proj", ".ple.value_proj"}) {
                    if (!accepts(layer.prefix + suffix)) return false;
                }
            }
        }
        return eligible;
    }

    bool has_qwen27_dflash2_nax_qmv() const {
        const bool flash_family = !dense_27b && !glm && !inkling2 && !deepseek && !bailing && !ernie55 && !nemochonk;
        if ((!dense_27b && !flash_family) || !dflash2_model || dflash2_model->weights.fc.bits != 4 ||
            dflash2_model->config.block_size < 8 || !nax_verify_qmv::available()) return false;
        std::call_once(dflash2_affine_nax_once, [this] {
            dflash2_affine_nax_ready = dense_27b
                ? Qwen27DFlash2Driver::has_affine_nax_projections(weights, dflash2_qwen27_layers, head_name)
                : has_flash_dflash2_nax_projections();
        });
        return dflash2_affine_nax_ready;
    }

    void validate_qwen27_dflash2_nax() const {
        if (!has_qwen27_dflash2_nax_qmv()) {
            throw std::invalid_argument("DFlash2 NAX projection requires a Q4 draft with at least eight rows and supported affine target projections on a NAX GPU");
        }
    }
    mutable std::optional<glm53::Parameters> glm;
    mutable std::optional<glm_mtp::Parameters> glm_nextn;
    std::vector<uint32_t> glm_mtp_eos;
    Model(bool yarn_4x, bool dense_27b) : rotary(yarn_4x), dense_27b(dense_27b) {}

    ~Model() {
        load_prewarm.join();
        const uint64_t gen = weights.generation;
        glm_kda_prefill::erase_generation(gen);
        glm_kda_decode::erase_generation(gen);
        glm_hc_prefill::erase_generation(gen);
        glm_hc_decode::erase_generation(gen);
        glm53::erase_mla_hoist_generation(gen);
        if (glm && glm->generation != gen) {
            glm_kda_prefill::erase_generation(glm->generation);
            glm_kda_decode::erase_generation(glm->generation);
        }
    }

    int width() const { return dense_27b ? qwen35::hidden_size : flash_geom.hidden_size; }
    int stream_count() const { return dense_27b ? 1 : streams; }

    const ple_detail::MappedSource& ple_source(size_t layer_idx) const {
        if (layer_idx < ple_by_layer.size() && ple_by_layer[layer_idx]) {
            return ple_by_layer[layer_idx];
        }
        static const ple_detail::MappedSource empty{};
        return empty;
    }

    // Must remain the last member so destruction joins before model state tears down.
    LoadPrewarm load_prewarm;
};

struct Cache {
    flash_decode_moe::State decode_moe;
    AttentionCache attention;
    PleCache ple;
    qwen35::Cache dense;
};

auto flash_cache_roots(const Cache& cache) {
    const auto& a = cache.attention;
    return std::array{&a.conv_tail, &a.recurrent, &a.keys, &a.values,
                      &a.index_keys, &a.index_tail, &a.index_tail_positions,
                      &a.index_keys_f32, &cache.ple.conv_tail};
}

void keep_cache_roots(auto& pending, const Cache& cache) {
    for (const auto* root : flash_cache_roots(cache)) {
        pending.keep(*root);
    }
}

// One savepoint of every layer. Fused expert bindings are weight-derived and stay shared.
struct SessionMark {
    struct Layer {
        transaction::AttentionMark attention;
        transaction::PleMark ple;
        transaction::DenseMark dense;
    };
    std::vector<Layer> layers;
    std::vector<transaction::GlmMark> glm;
    std::optional<glm_mtp::Mark> glm_mtp;
    std::optional<Qwen27DFlash2Mark> qwen27_dflash2;
    std::optional<flash_dflash2::FlashDFlash2Mark> flash_dflash2;
};

struct DeepSeekCopyStats {
    uint64_t steps = 0;
    uint64_t draft_steps = 0;
    uint64_t draft_tokens = 0;
    uint64_t accepted = 0;
    uint64_t committed = 0;
};

// Steps of the Inkling 2 or ERNIE 5.5 DSpark head.
struct DsparkStats {
    uint64_t steps = 0;
    uint64_t draft_tokens = 0;
    uint64_t accepted = 0;
    uint64_t committed = 0;
};

struct DeepSeekDsparkStats {
    uint64_t steps = 0;
    uint64_t draft_tokens = 0;
    uint64_t accepted = 0;
    uint64_t committed = 0;
    uint64_t copy_short_circuits = 0;
};

// Set VESPERFORGE_DSV41_DSPARK=0 to disable DSpark drafting at runtime.
bool deepseek_dspark_enabled() {
    const char* env = std::getenv("VESPERFORGE_DSV41_DSPARK");
    return !env || std::strcmp(env, "0") != 0;
}

// Five drafts and the current token fit the prewarmed six-row Trellis kernel.
// VESPERFORGE_DSV41_DSPARK_K pins the single-stream draft limit from 0 to 5.
std::optional<int> deepseek_dspark_fixed_k() {
    const char* env = std::getenv("VESPERFORGE_DSV41_DSPARK_K");
    if (!env || !*env) {
        return std::nullopt;
    }
    char* end = nullptr;
    const long val = std::strtol(env, &end, 10);
    if (!end || *end != '\0' || val < 0) {
        return std::nullopt;
    }
    return static_cast<int>(std::min<long>(val, 5));
}

int deepseek_dspark_k() {
    return deepseek_dspark_fixed_k().value_or(5);
}

int deepseek_dspark_batch_k(size_t width, bool trellis) noexcept {
    const char* env = std::getenv("VESPERFORGE_DSV41_DSPARK_BATCH_K");
    if (env || !trellis || width < 2 || width > 4) {
        return dsv41::resolve_dspark_batch_k(env, width, trellis, 0, 0, 0);
    }
    const int cores = device_gpu_cores();
    if (cores <= 32) {
        return 0;
    }
    static const auto memory = []() noexcept -> std::pair<uint64_t, uint64_t> {
        uint64_t physical = 0;
        size_t size = sizeof(physical);
        if (sysctlbyname("hw.memsize", &physical, &size, nullptr, 0) != 0 ||
            size != sizeof(physical)) return {};
        try {
            const auto* metal = mx::metal::device(mx::Device::gpu).mtl_device();
            return {physical, metal ? metal->recommendedMaxWorkingSetSize() : 0};
        } catch (...) {
            return {};
        }
    }();
    return dsv41::resolve_dspark_batch_k(env, width, trellis, cores, memory.first, memory.second);
}

bool deepseek_dspark_maintain(const dsv41::Model& model) {
    // Keep the rings warm when an eligible batch forms after single-lane decode.
    return deepseek_dspark_enabled() &&
        (deepseek_dspark_k() > 0 || deepseek_dspark_batch_k(4, model.weights.has_trellis_weights()) > 0);
}

// Optional DSpark prefix cutoff on the cumulative product of draft confidences (default 0.15).
float deepseek_dspark_conf_threshold() {
    const char* env = std::getenv("VESPERFORGE_DSV41_DSPARK_CONF");
    if (!env || !*env) {
        return 0.15f;
    }
    char* end = nullptr;
    const float val = std::strtof(env, &end);
    if (!end || *end != '\0' || !std::isfinite(val)) {
        return 0.15f;
    }
    return std::clamp(val, 0.0f, 1.0f);
}

// Single-lane total draft ceiling for anchored copy extension after DSpark
// (default MAX_SINGLE_VERIFY_ROWS - 1 = 15, i.e. 16 verify rows).
// Set VESPERFORGE_DSV41_COPY_EXT_MAX=0 to select the stock control
// (capped at min(draft_limit, dspark_limit) with stock CopyDraftWindow reset, single-lane
// copy lookups of the newest slot entry only and no eight-draft first unanchored step),
// or 1..15 to cap total drafts explicitly.
int deepseek_copy_ext_max() {
    constexpr int max_drafts = dsv41::MAX_SINGLE_VERIFY_ROWS - 1;
    const char* env = std::getenv("VESPERFORGE_DSV41_COPY_EXT_MAX");
    if (!env || !*env) {
        return max_drafts;
    }
    char* end = nullptr;
    const long val = std::strtol(env, &end, 10);
    if (!end || *end != '\0' || val < 0) {
        return max_drafts;
    }
    return static_cast<int>(std::min<long>(val, max_drafts));
}

// VESPERFORGE_DSV41_COPY_DRAFT_K fixes the single-lane copy width (0 disables,
// values above 4 clamp to 4). When unset, the single-lane width adapts.
std::optional<int> deepseek_copy_draft_k() {
    const char* env = std::getenv("VESPERFORGE_DSV41_COPY_DRAFT_K");
    if (!env || !*env) {
        return std::nullopt;
    }
    char* end = nullptr;
    const long val = std::strtol(env, &end, 10);
    if (!end || *end != '\0' || val < 0) {
        return std::nullopt;
    }
    return static_cast<int>(std::min<long>(val, 4));
}

// N-gram length for DeepSeek unanchored copy matching (default 3, bounded to CopyHistory).
int deepseek_copy_ngram() {
    const char* env = std::getenv("VESPERFORGE_DSV41_COPY_NGRAM");
    if (!env || !*env) {
        return 3;
    }
    char* end = nullptr;
    const long val = std::strtol(env, &end, 10);
    if (!end || *end != '\0') {
        return 3;
    }
    return static_cast<int>(
        std::clamp<long>(val, flash_mtp::CopyHistory::min_ngram, flash_mtp::CopyHistory::max_ngram));
}

bool copy_draft_enabled();

struct Session {
    const Model& model;
    int context_len;
    bool limit_snapshot_capacity = false;
    bool preserve_dflash_on_savepoint = false;
    void* active_snapshot_importer = nullptr;
    std::vector<Cache> layers;
    std::vector<glm53::Cache> glm;
    std::optional<dsv41::Session> deepseek;
    std::optional<bailing::BailingSession> bailing;
    std::optional<inkling2::Inkling2Session> inkling2;
    std::optional<ernie55::Ernie55Session> ernie55;
    std::optional<nemochonk::NemoChonkSession> nemochonk;
    // Committed trunk inputs that Inkling 2, ERNIE 5.5, Flash DFlash2 and Qwen27 DFlash2 decode
    // copy drafts from.
    std::optional<HistoryCopyDraft> history_copy;
    DsparkStats dspark_stats{};
    transaction::Stack<ernie55::Ernie55Mark> ernie55_savepoints;
    transaction::Stack<nemochonk::NemoChonkMark> nemochonk_savepoints;
    transaction::Stack<std::optional<bailing::BailingSession>> bailing_savepoints;
    // Committed Bailing trunk inputs since trunk position `bailing_copy_base`. A single NextN
    // lane copies verification rows from it while it covers every input up to the trunk.
    std::optional<flash_mtp::CopyHistory> bailing_copy;
    int64_t bailing_copy_base = 0;
    std::optional<flash_mtp::CopyHistory> deepseek_copy;
    dsv41::CopyDraftWindow deepseek_copy_window;
    dsv41::DsparkDraftBudget deepseek_dspark_budget;
    bool copy_streak_active = false;
    DeepSeekCopyStats deepseek_copy_stats{};
    DeepSeekDsparkStats deepseek_dspark_stats{};
    transaction::Stack<SessionMark> savepoints;
    // Same-process plan comparison (tools/lossy_gate.py): device scores captured by the
    // next single-lane readout, and recurrent-state probes.
    int capture_slot = -1;
    std::array<std::optional<Array>, 2> captured;
    std::vector<std::vector<Array>> probes;
    // Present only after vf_text_mtp_enable. Plain sessions never touch it.
    std::optional<qwen27_mtp::State> mtp;
    std::optional<flash_mtp::State> flash_mtp;
    std::optional<flash_dflash2::FlashDFlash2Session> flash_dflash2;
#ifdef VESPERFORGE_TEST_FLASH_HC_TAPS
    void* flash_hc_tap_context = nullptr;
    void (*flash_hc_tap_trace)(void*, int, int, dflash2::TapAdapter,
                               const Array&, const Array*, const Array*) = nullptr;
    void (*flash_hc_feature_trace)(void*, int, int, const Array&) = nullptr;
#endif
    std::optional<Qwen27DFlash2Session> qwen27_dflash2;
    std::optional<Inkling2DFlash2Session> inkling2_dflash2;
    std::optional<glm_mtp::State> glm_mtp_state;
    // Set while a verification check replays plain decodes that must not fold the head.
    bool fold_suppressed = false;
    // Terminal tokens of the running request (EOS unless ignored, stop_token_ids). An MTP
    // verification whose row 0 yields one keeps only row 0 (the S1 frontier), so the trunk
    // never holds the terminal input a plain decode would not have fed.
    std::vector<uint32_t> stop_ids;

    bool stops(uint32_t token) const {
        return std::find(stop_ids.begin(), stop_ids.end(), token) != stop_ids.end();
    }

    void restart_bailing_copy() {
        if (bailing_copy) {
            bailing_copy->reset();
            bailing_copy_base = bailing ? bailing->position() : 0;
        }
    }

    // Start a new trunk. Set VESPERFORGE_COPY_DRAFT=0 to verify only the head drafts.
    void restart_history_copy(bool has_head) {
        dspark_stats = {};
        if (!has_head || !copy_draft_enabled()) {
            history_copy.reset();
        } else if (history_copy) {
            history_copy->restart(0);
            history_copy->stats = {};
        } else {
            history_copy.emplace();
        }
    }

    // Record a verified Inkling 2 or ERNIE 5.5 step: `inputs` holds the current token and its
    // drafts, and the first `committed` of them stay in the trunk.
    void settle_draft_step(int copied, std::span<const int32_t> inputs, int accepted, size_t committed,
                           bool dspark_ready = true) {
        const int drafted = static_cast<int>(inputs.size()) - 1;
        if (history_copy) {
            history_copy->settle(copied, drafted, accepted);
            std::array<uint32_t, dsv41::MAX_COPY_BATCH_EMIT> kept{};
            std::copy_n(inputs.begin(), committed, kept.begin());
            history_copy->append({kept.data(), committed});
        }
        if (copied > 0) {
            history_copy->stats.committed += committed;
        } else if (dspark_ready) {
            ++dspark_stats.steps;
            dspark_stats.draft_tokens += static_cast<uint64_t>(drafted);
            dspark_stats.accepted += static_cast<uint64_t>(accepted);
            dspark_stats.committed += committed;
        }
    }

    void append_bailing_copy(std::span<const uint32_t> ids) {
        if (bailing_copy) {
            bailing_copy->append(ids);
        }
    }

    bool bailing_copy_ready() const {
        return bailing_copy && bailing && bailing_copy_base + bailing_copy->length() == bailing->position();
    }

    // A trunk step outside the single-session MTP timeline ends drafting.
    void leave_mtp(bool keep_dflash = false) {
        if (mtp) {
            mtp->invalidate();
        }
        if (flash_mtp) {
            flash_mtp->invalidate();
        }
        if (flash_dflash2 && !keep_dflash) {
            const bool was_valid = flash_dflash2->valid;
            flash_dflash2->invalidate();
            if (was_valid && history_copy) {
                history_copy->restart(0);
            }
        }
        if (qwen27_dflash2 && !keep_dflash) {
            const bool was_valid = qwen27_dflash2->valid;
            qwen27_dflash2->invalidate();
            if (was_valid && history_copy) {
                history_copy->restart(0);
            }
        }
        if (inkling2_dflash2) {
            inkling2_dflash2->invalidate();
            if (inkling2) inkling2->clear_external_taps();
        }
        if (glm_mtp_state) {
            glm_mtp::invalidate(*glm_mtp_state);
        }
    }

    void attach_flash_dflash2(std::shared_ptr<const dflash2::DFlash2Model> dflash_model) {
        if (model.dense_27b || model.glm) {
            throw std::invalid_argument("DFlash2 attachment requires a Flash-Next or Qwen4 model");
        }
        if (!dflash_model) {
            throw std::invalid_argument("DFlash2 attachment requires a non-null model");
        }
        if (dflash_model->config.hidden_size != model.flash_geom.hidden_size) {
            throw std::invalid_argument("DFlash2 hidden_size does not match trunk geometry");
        }
        if (dflash_model->config.vocab_size != vocabulary) {
            throw std::invalid_argument("DFlash2 vocab_size does not match trunk vocabulary");
        }
        flash_dflash2.emplace(std::move(dflash_model), static_cast<int>(model.layers.size()));
        if (flash_mtp) {
            flash_mtp->invalidate();
        }
        restart_history_copy(true);
    }

    void attach_qwen27_dflash2(std::shared_ptr<const dflash2::DFlash2Model> dflash_model) {
        if (!model.dense_27b) {
            throw std::invalid_argument("Qwen27 DFlash2 attachment requires a Qwen3.8-27B model");
        }
        if (!dflash_model) {
            throw std::invalid_argument("DFlash2 attachment requires a non-null model");
        }
        if (dflash_model->config.tap_adapter != dflash2::TapAdapter::SingleStreamPostLayer) {
            throw std::invalid_argument("Qwen27 DFlash2 requires SingleStreamPostLayer tap adapter");
        }
        if (dflash_model->config.hidden_size != qwen35::hidden_size) {
            throw std::invalid_argument("DFlash2 hidden_size does not match trunk geometry");
        }
        const auto vocab = model.weights.embedding_vocab(embedding_name);
        if (dflash_model->config.vocab_size != vocab) {
            throw std::invalid_argument("DFlash2 vocab_size does not match trunk vocabulary");
        }
        qwen27_dflash2.emplace(std::move(dflash_model), static_cast<int>(model.layers.size()));
        if (mtp) {
            mtp->invalidate();
        }
        int64_t trunk_pos = 0;
        for (size_t i = 0; i < layers.size() && i < model.layers.size(); ++i) {
            if (!model.layers[i].linear) {
                trunk_pos = layers[i].dense.length;
                break;
            }
        }
        restart_history_copy(true);
        if (history_copy && trunk_pos > 0) {
            history_copy->restart(trunk_pos);
        }
    }

    void attach_inkling2_dflash2(std::shared_ptr<const dflash2::DFlash2Model> dflash_model) {
        if (!model.inkling2 || !inkling2) {
            throw std::invalid_argument("Inkling2 DFlash2 attachment requires an Inkling-2 session");
        }
        if (model.inkling2->mtp) {
            throw std::logic_error("external DFlash2 draft cannot be combined with built-in DSpark");
        }
        if (!dflash_model) {
            throw std::invalid_argument("Inkling2 DFlash2 attachment requires a non-null model");
        }
        inkling2_dflash2.emplace(std::move(dflash_model), model.inkling2->config);
        inkling2->set_external_taps(inkling2_dflash2->tap_spec());
        if (!history_copy && copy_draft_enabled()) {
            history_copy.emplace();
            history_copy->restart(inkling2->position());
        }
    }

    Session(const Model& model, int context_len) : model(model), context_len(context_len) {
        reset();
    }

    void set_context_limit(int new_limit, size_t consumed) {
        if (context_len <= 0 || new_limit < context_len || new_limit <= 0 ||
            static_cast<size_t>(new_limit) < consumed || static_cast<size_t>(new_limit) > model.max_context) {
            throw std::invalid_argument("invalid session context limit");
        }
        for (auto& cache : layers) {
            cache.attention.max_capacity = new_limit;
            cache.dense.max_capacity = new_limit;
        }
        for (auto& cache : glm) {
            cache.set_context_limit(new_limit);
        }
        if (mtp) {
            mtp->kv.max_capacity = new_limit;
        }
        if (flash_mtp) {
            flash_mtp->attention.max_capacity = new_limit;
        }
        if (glm_mtp_state) {
            glm_mtp_state->cache.set_context_limit(new_limit);
        }
        if (deepseek) {
            deepseek->set_context_limit(new_limit);
        }
        if (nemochonk) {
            nemochonk->set_context_limit(*model.nemochonk, new_limit);
        }
        context_len = new_limit;
        limit_snapshot_capacity = true;
    }

    void reset() {
        if (active_snapshot_importer) {
            throw std::invalid_argument("cannot reset a session while a snapshot import is active");
        }
        savepoints.clear();
        bailing_savepoints.clear();
        ernie55_savepoints.clear();
        nemochonk_savepoints.clear();
        if (model.nemochonk) {
            if (!model.nemochonk_finished) throw std::invalid_argument("NemoChonk weights are incomplete");
            if (nemochonk) {
                nemochonk->reset();
                nemochonk->set_context_limit(*model.nemochonk, context_len);
            } else {
                nemochonk = nemochonk::NemoChonkSession::create(*model.nemochonk, context_len);
            }
            return;
        }
        if (model.ernie55) {
            if (!model.ernie55_finished) throw std::invalid_argument("ERNIE 5.5 weights are incomplete");
            if (ernie55) ernie55->reset();
            else ernie55.emplace(*model.ernie55);
            restart_history_copy(model.ernie55->dspark.has_value());
            return;
        }
        if (model.inkling2) {
            if (!model.inkling2_finished) throw std::invalid_argument("Inkling 2 weights are incomplete");
            if (inkling2) {
                inkling2->reset();
            } else {
                inkling2.emplace(model.inkling2->config);
            }
            restart_history_copy(model.inkling2->mtp.has_value() || model.dflash2_model != nullptr);
            if (inkling2_dflash2) {
                inkling2_dflash2->reset();
                inkling2->set_external_taps(inkling2_dflash2->tap_spec());
            }
            return;
        }
        if (model.bailing) {
            if (!model.bailing_finished) throw std::invalid_argument("Bailing weights are incomplete");
            const bool mtp_enabled = bailing && bailing->mtp_enabled;
            bailing.emplace(model.bailing->config, model.bailing_kv_mode);
            bailing->mtp_enabled = mtp_enabled;
            restart_bailing_copy();
            return;
        }
        if (model.deepseek) {
            const bool bos_sink_guard = deepseek ? deepseek->bos_sink_guard : model.deepseek->has_bos_sink_guard;
            deepseek.emplace(model.deepseek->config, context_len);
            deepseek->bos_sink_guard = bos_sink_guard;
            if (deepseek_copy_draft_k() != 0) {
                deepseek_copy.emplace(deepseek_copy_ngram());
            } else {
                deepseek_copy.reset();
            }
            deepseek_copy_window = {};
            deepseek_dspark_budget = {};
            copy_streak_active = false;
            deepseek_copy_stats = {};
            deepseek_dspark_stats = {};
        }
        captured = {};
        probes.clear();
        auto next_layers = std::vector<Cache>(model.layers.size());
        for (auto& cache : next_layers) {
            cache.attention.max_capacity = context_len;
            cache.dense.max_capacity = context_len;
        }
        auto next_glm = model.glm ? std::vector<glm53::Cache>(glm53::layers, glm53::Cache(context_len))
                                  : std::vector<glm53::Cache>();
        layers = std::move(next_layers);
        glm = std::move(next_glm);
        if (mtp) {
            auto opts = mtp->options;
            mtp.emplace(qwen27_mtp::State{.options = opts});
            mtp->kv.max_capacity = context_len;
        }
        if (flash_mtp) {
            flash_mtp.emplace(context_len);
        }
        if (flash_dflash2) {
            flash_dflash2->reset();
            if (flash_mtp) {
                flash_mtp->invalidate();
            }
            restart_history_copy(true);
        }
        if (qwen27_dflash2) {
            qwen27_dflash2->reset();
            if (mtp) {
                mtp->invalidate();
            }
            restart_history_copy(true);
        }
        if (glm_mtp_state) {
            glm_mtp_state.emplace(context_len);
        }
    }

    SessionMark capture_trunk() {
        SessionMark mark;
        mark.layers.reserve(layers.size());
        for (const auto& cache : layers) {
            mark.layers.push_back({transaction::capture(cache.attention), transaction::capture(cache.ple),
                                   transaction::capture(cache.dense)});
        }
        mark.glm.reserve(glm.size());
        for (const auto& cache : glm) {
            mark.glm.push_back(transaction::capture(cache));
        }
        if (glm_mtp_state) {
            mark.glm_mtp = glm_mtp::capture(*glm_mtp_state);
        }
        if (qwen27_dflash2) {
            mark.qwen27_dflash2 = qwen27_dflash2->capture(preserve_dflash_on_savepoint);
        }
        if (flash_dflash2) {
            mark.flash_dflash2 = flash_dflash2->capture(preserve_dflash_on_savepoint);
        }
        return mark;
    }

    uint64_t savepoint(bool single_step) {
        if (nemochonk) return nemochonk_savepoints.push(nemochonk->capture_mark());
        if (ernie55) return ernie55_savepoints.push(ernie55->capture_mark());
        if (inkling2) return inkling2->savepoint();
        if (bailing) return bailing_savepoints.push(*bailing);
        if (deepseek) {
            return transaction::savepoint(*deepseek, *model.deepseek, single_step);
        }
        return savepoints.push(capture_trunk());
    }

    // A rollback moves the trunk off the head's timeline: the head stops drafting.
    void rollback(uint64_t id) {
        if (nemochonk) {
            nemochonk->restore_mark(nemochonk_savepoints.rollback_to(id));
            return;
        }
        if (ernie55) {
            ernie55->restore_mark(ernie55_savepoints.rollback_to(id));
            if (history_copy) history_copy->restart(ernie55->position());
            return;
        }
        if (inkling2) {
            inkling2->rollback(id);
            if (history_copy) history_copy->restart(inkling2->position());
            if (inkling2_dflash2) {
                inkling2_dflash2->invalidate();
                inkling2->clear_external_taps();
            }
            return;
        }
        if (bailing) {
            bailing = bailing_savepoints.rollback_to(id);
            restart_bailing_copy();
            return;
        }
        if (deepseek) {
            transaction::rollback(*deepseek, id);
            deepseek_copy_window = {};
            deepseek_dspark_budget = {};
            copy_streak_active = false;
            if (deepseek_copy) {
                deepseek_copy->reset();
            }
            return;
        }
        const auto& mark = savepoints.rollback_to(id);
        restore_trunk(mark);
        leave_mtp(preserve_dflash_on_savepoint &&
                  (mark.qwen27_dflash2.has_value() || mark.flash_dflash2.has_value()));
    }

    void restore_trunk(const SessionMark& mark) {
        transaction::require(mark.layers.size() == layers.size() && mark.glm.size() == glm.size(),
                             "session layout changed after savepoint");
        for (size_t i = 0; i < layers.size(); ++i) {
            transaction::restore(layers[i].attention, mark.layers[i].attention);
            transaction::restore(layers[i].ple, mark.layers[i].ple);
            transaction::restore(layers[i].dense, mark.layers[i].dense);
        }
        for (size_t i = 0; i < glm.size(); ++i) {
            transaction::restore(glm[i], mark.glm[i]);
        }
        if (glm_mtp_state && mark.glm_mtp) {
            glm_mtp::restore(*glm_mtp_state, *mark.glm_mtp);
        }
        if (preserve_dflash_on_savepoint && qwen27_dflash2 && mark.qwen27_dflash2) {
            qwen27_dflash2->restore(*mark.qwen27_dflash2);
            if (history_copy) {
                history_copy->restart(qwen27_dflash2->state.committed_length());
            }
        }
        if (preserve_dflash_on_savepoint && flash_dflash2 && mark.flash_dflash2) {
            flash_dflash2->restore(*mark.flash_dflash2);
            if (history_copy) {
                history_copy->restart(flash_dflash2->state.committed_length());
            }
        }
    }

    void restore_trunk(uint64_t id) { restore_trunk(savepoints.rollback_to(id)); }

    void commit(uint64_t id) {
        if (nemochonk) {
            nemochonk_savepoints.commit(id);
            return;
        }
        if (ernie55) {
            ernie55_savepoints.commit(id);
            return;
        }
        if (inkling2) {
            inkling2->commit(id);
            return;
        }
        if (bailing) {
            bailing_savepoints.commit(id);
            return;
        }
        if (deepseek) {
            transaction::commit(*deepseek, id);
            return;
        }
        savepoints.commit(id);
    }
};

// Whether `rows` more decode rows fit the buffers of a Flash session that has decoded before,
// so its next steps allocate no cache. Sessions near the dense to sparse switch and other
// model families answer false.
bool decode_room(const Session& session, int rows) {
    constexpr int settled_rows = 4096;
    if (session.layers.empty() || session.model.dense_27b || session.model.glm || session.deepseek) {
        return false;
    }
    const auto fits = [&](const AttentionCache& cache) {
        if (cache.kv_length < settled_rows || !cache.index_keys || !cache.index_bank_rows) {
            return false;
        }
        const int wanted = cache.kv_length + rows;
        const int end = session.context_len > 0 ? std::min(wanted, session.context_len) : wanted;
        const int blocks = end / attention_detail::block_size;
        // Each row selects at most block_budget cold pages. The unfinished
        // block is in the appended region because the cold prefix is aligned.
        const bool kv_room = cache.paged
            ? cache.paged->decode_room(end, rows * attention_detail::block_budget)
            : cache.keys && cache.values && cache.keys->shape(1) >= end && cache.values->shape(1) >= end;
        if (!kv_room || cache.index_keys->shape(0) < blocks) return false;
        if (!qsa_singleton::bank_enabled()) return blocks <= cache.index_bank_rows;
        const auto dtype = cache.index_keys->dtype();
        if (dtype == mx::float32 || !attention_detail::index_f32_enabled()) return true;
        int mirror_capacity = cache.index_keys_f32 ? cache.index_keys_f32->shape(0) : 0;
        const int last = std::max(cache.index_bank_rows, blocks);
        if (!attention_detail::index_fused_capable(dtype)) return mirror_capacity >= last;
        for (int active = cache.index_bank_rows; active <= last; ++active) {
            if (attention_detail::index_fused_select(active)) {
                mirror_capacity = 0;
            } else if (mirror_capacity < active) {
                return false;
            }
        }
        return true;
    };
    for (size_t i = 0; i < session.layers.size(); ++i) {
        if (!session.model.layers[i].linear && !fits(session.layers[i].attention)) {
            return false;
        }
    }
    return !session.flash_mtp || !session.flash_mtp->valid || fits(session.flash_mtp->attention);
}

struct VisionSpan {
    const void* embedding;
    size_t offset;
    size_t first_row;
    size_t rows;
};

Array silu(const Array& x) {
    return x * mx::sigmoid(x);
}

Array hc_norm(const Array& x, const Array& weight) {
    const int hidden = x.shape(-1) / streams;
    auto groups = mx::reshape(mx::astype(x, mx::float32), {-1, streams, hidden});
    groups = groups * mx::rsqrt(mx::mean(mx::square(groups), -1, true) + 1e-6F);
    auto scale = 1.0F + mx::reshape(mx::astype(weight, mx::float32), {streams, hidden});
    return mx::astype(mx::reshape(groups * scale, x.shape()), x.dtype());
}

Array hc_mix(const Weights& weights, const std::string& prefix, const Array& normed,
             bool exact_lanes = false, bool bulk = false) {
    const int hidden = normed.shape(-1) / streams;
    auto projected = weights.linear(normed, prefix + ".input_mix_weight_down", exact_lanes);
    auto down = bulk ? flash_hc_bulk::silu_quarter(projected)
                     : silu(projected / Array(streams, projected.dtype()));
    const auto up_name = prefix + ".input_mix_weight_up";
    if (bulk) {
        if (auto fused = flash_hc_bulk::project_up_mix(weights, up_name, down, normed)) {
            return *fused;
        }
    }
    auto up = weights.linear(down, up_name, exact_lanes);
    if (bulk) {
        return flash_hc_bulk::mix_up_mean(up, normed);
    }
    auto mix = mx::sigmoid(up);
    return mx::mean(mx::reshape(mix * normed, {-1, streams, hidden}), -2);
}

thread_local uint64_t hc_cross_writes = 0;
thread_local uint64_t hc_cross_flushes = 0;
thread_local uint64_t ple_pair_gathers = 0;
thread_local uint64_t verify_device_readouts = 0;
using HcResidual = std::optional<std::pair<Array, Array>>;

Array hc_write(const Array& x, const Array& branch, const Array& injection) {
    auto update = mx::expand_dims(branch, 1) * mx::expand_dims(injection, 2);
    return x + mx::reshape(update, x.shape());
}

#ifdef VESPERFORGE_TEST_FLASH_HC_TAPS
void trace_flash_hc_tap(const Session& session, int layer, int start, dflash2::TapAdapter source,
                        const Array& input, const HcResidual& carry = {}) {
    if (session.flash_hc_tap_trace) {
        session.flash_hc_tap_trace(session.flash_hc_tap_context, layer, start, source, input,
                                   carry ? &carry->first : nullptr, carry ? &carry->second : nullptr);
    }
}

void trace_flash_hc_feature(const Session& session, int layer, int start,
                            dflash2::TapAdapter source, const Array& feature) {
    if (source == dflash2::TapAdapter::PostLayerHcMean4 && session.flash_hc_feature_trace) {
        session.flash_hc_feature_trace(session.flash_hc_tap_context, layer, start, feature);
    }
}
#endif

void flush_hc_residual(Array& x, HcResidual& residual) {
    if (residual) {
        x = hc_write(x, residual->first, residual->second);
        residual.reset();
        ++hc_cross_flushes;
    }
}

Array hc_injection(const Weights& weights, const std::string& prefix, const Array& normed,
                   bool batch_decode = false, bool exact_lanes = false, bool bulk = false) {
    const auto inject = prefix + ".block_inject_weight";
    auto projected = batch_decode ? weights.linear(normed, inject, exact_lanes) : weights.linear_rows(normed, inject);
    if (bulk) {
        return flash_hc_bulk::inject_scale(projected);
    }
    return Array(2, projected.dtype()) * mx::sigmoid(projected / Array(streams, projected.dtype()));
}

template<class Branch>
Array hc_block(const Weights& weights, const std::string& prefix, const Array& x, Branch&& branch,
               bool batch_decode = false, bool exact_lanes = false, const Array* prepared = nullptr) {
    auto normed = prepared ? *prepared : hc_norm(x, weights.get(prefix + ".hc_norm.weight"));
    auto mixed = hc_mix(weights, prefix, normed, exact_lanes, false);
    auto injection = hc_injection(weights, prefix, normed, batch_decode, exact_lanes, false);
    return hc_write(x, branch(mixed), injection);
}

template<class Attention, class FeedForward>
Array hc_bulk_prefill_layer(const Weights& weights, const std::string& attn, const std::string& mlp,
                            Array x, Attention&& attention_branch, FeedForward&& mlp_branch,
                            HcResidual* carry = nullptr, bool fuse_mix = false,
                            bool defer_out = true) {
    Array normed = [&] {
        if (carry && *carry) {
            auto p = flash_hc_bulk::write_normalize(x, (*carry)->first, (*carry)->second,
                                                    weights.get(attn + ".hc_norm.weight"));
            x = std::move(p.residual);
            carry->reset();
            return std::move(p.normed);
        }
        return flash_hc_bulk::normalize(x, weights.get(attn + ".hc_norm.weight"));
    }();
    const auto mixed = hc_mix(weights, attn, normed, false, fuse_mix);
    const auto injection = hc_injection(weights, attn, normed, false, false, fuse_mix);
    const auto prepared = flash_hc_bulk::write_normalize(x, attention_branch(mixed), injection,
                                                         weights.get(mlp + ".hc_norm.weight"));
    if (carry && defer_out) {
        const auto mlp_mixed = hc_mix(weights, mlp, prepared.normed, false, fuse_mix);
        auto mlp_inj = hc_injection(weights, mlp, prepared.normed, false, false, fuse_mix);
        carry->emplace(mlp_branch(mlp_mixed), std::move(mlp_inj));
        return prepared.residual;
    }
    const auto mlp_mixed = hc_mix(weights, mlp, prepared.normed, false, fuse_mix);
    const auto mlp_inj = hc_injection(weights, mlp, prepared.normed, false, false, fuse_mix);
    return hc_write(prepared.residual, mlp_branch(mlp_mixed), mlp_inj);
}

template<class Attention, class FeedForward>
Array hc_layer(const Weights& weights, const std::string& prefix, Array x,
               Attention&& attention_branch, FeedForward&& mlp_branch,
               bool fused, bool batch, bool exact_lanes, HcResidual* carry = nullptr) {
    const auto attn = prefix + ".attn_hyper_connection";
    const auto mlp = prefix + ".mlp_hyper_connection";
    auto a = [&]() -> std::optional<flash_hc_v2::Result> {
        if (!fused) {
            return std::nullopt;
        }
        if (carry && *carry) {
            const flash_hc_v2::ResidualWrite write{(*carry)->first, (*carry)->second};
            return flash_hc_v2::project(weights, attn, x, true, &write);
        }
        return flash_hc_v2::project(weights, attn, x, true);
    }();
    if (!a) {
        if (carry) {
            flush_hc_residual(x, *carry);
        }
        return hc_block(weights, mlp, hc_block(weights, attn, x, attention_branch, batch, exact_lanes),
                        mlp_branch, batch, exact_lanes);
    }
    if (carry && *carry) {
        x = a->residual;
        carry->reset();
        ++hc_cross_writes;
    }
    auto branch = attention_branch(a->mixed);
    const flash_hc_v2::ResidualWrite write{branch, a->injection};
    auto m = flash_hc_v2::project(weights, mlp, x, true, &write);
    if (!m) {
        return hc_block(weights, mlp, hc_write(x, branch, a->injection), mlp_branch, batch, exact_lanes);
    }
    auto output = mlp_branch(m->mixed);
    if (carry) {
        carry->emplace(std::move(output), m->injection);
        return m->residual;
    }
    return hc_write(m->residual, output, m->injection);
}

std::string flash_moe_routes(const Model& model) {
    using Reasons = std::map<std::string_view, size_t>;
    Reasons prefill, decode, shared;
    const auto& w = model.weights;
    const DecodeHotWeightsScope hot(w, true, 1, true);
    const bool gpu = mx::default_device() == mx::Device::gpu;
    const bool nax = gpu && mx::metal::is_nax_available();
    const bool decode_enabled = flash_decode_moe::flag("VESPERFORGE_FLASH_DECODE_MOE", true);
    const auto format = [&](const std::string& base) -> std::string_view {
        if (w.mode(base) == QuantMode::mxfp4) return "mxfp4";
        if (w.has(base + ".scales") && !flash_decode_moe::supported_bits(w.quant(base).bits)) {
            return "unsupported_bits";
        }
        return {};
    };
    for (const auto& layer : model.layers) {
        const auto mlp = layer.prefix + ".mlp";
        const auto routed = mlp + ".switch_mlp";
        const auto expert = mlp + ".shared_expert";
        const auto* rotation = model.weights.rotation(routed);
        const auto reason = [&](const std::string& prefix, const std::string& selector = {}) {
            for (const auto* proj : {".gate_proj", ".up_proj", ".down_proj"}) {
                if (const auto why = format(prefix + proj); !why.empty()) return why;
            }
            return selector.empty() ? std::string_view{} : format(selector);
        };
        const auto quant = reason(routed);
        const bool rotated_separately = rotation && rotation->up != rotation->gate;
        const auto plan = gpu && decode_enabled && quant.empty() && !rotated_separately
            ? flash_decode_moe::make_plan(w, mlp, false) : std::nullopt;
        const bool decode_ok = plan && flash_decode_moe::supported_top_k(model.top_k, plan->experts);
        ++decode[!gpu ? "cpu" : !decode_enabled ? "disabled" : !quant.empty() ? quant :
                 rotated_separately ? "split_rotation" : !plan ? "layout" :
                 !decode_ok ? "top_k" : "eligible"];
        const auto shared_quant = reason(expert, mlp + ".shared_expert_gate");
        ++shared[!shared_quant.empty() ? shared_quant : !decode_ok ? "decode_fallback" :
                 w.has_fast_mlp(expert) || w.has_fast(mlp + ".shared_expert_gate") ? "fast_weights" :
                 plan->fuse_shared() ? "eligible" : "layout"];
        ++prefill[!gpu ? "cpu" : !nax ? "non-NAX" : !flash_prefill_seg::requested() ||
                  !flash_prefill_moe::requested() ? "disabled" : !quant.empty() ? quant :
                  rotated_separately ? "split_rotation" :
                  !flash_prefill_seg::banks(w, routed, model.flash_geom.hidden_size) ? "layout" :
                  model.prefill_gate_up ? "eligible" : "probe"];
    }
    std::ostringstream out;
    out << "NAX=" << (nax ? "yes" : "no");
    const auto append = [&](const char* name, const Reasons& reasons) {
        out << ' ' << name << '=';
        const char* separator = "";
        for (const auto& [reason, count] : reasons) {
            out << separator << reason << '(' << count << ')';
            separator = ",";
        }
    };
    append("flash_prefill_seg", prefill);
    append("flash_decode_moe", decode);
    append("shared_expert", shared);
    return out.str();
}

Array moe(const Model& model, const std::string& prefix, const Array& x,
          flash_decode_moe::State* decode, bool exact_lanes = false, int top_k = 0) {
    const auto& w = model.weights;
    const int rows = x.shape(0);
    const int hidden = x.shape(1);  // 2560 (Flash-Next 80B) or 2048 (Qwen4-35B-A3B)
    const int k = top_k > 0 ? top_k : model.top_k;
    const auto gate_prefix = prefix + ".gate";
    const auto logits = [&] {
        const bool router_gemv_width = rows == 1 ||
            (decode && exact_lanes && rows <= flash_mtp::max_trunk_batch_rows &&
             flash_decode_moe::flag("VESPERFORGE_FLASH_ROUTER_GEMV_BATCH", model.scoped_batch_defaults));
        if (router_gemv_width && decode && x.dtype() == mx::bfloat16 &&
            mx::default_device() == mx::Device::gpu &&
            flash_decode_moe::flag("VESPERFORGE_FLASH_ROUTER_GEMV", model.scoped_batch_defaults)) {
            const auto& gate_weight = w.get(gate_prefix + ".weight");
            if (gate_weight.dtype() == x.dtype() && gate_weight.ndim() == 2 &&
                gate_weight.shape(1) == hidden &&
                flash_decode_moe::supported_router(gate_weight.shape(0), k) &&
                !w.has(gate_prefix + ".scales")) {
                return flash_decode_moe::router_logits(x, gate_weight);
            }
        }
        return w.linear(x, gate_prefix, exact_lanes);
    }();
    const int experts = logits.shape(-1);  // 512 or 256
    const bool router_supported = flash_decode_moe::supported_router(experts, k) &&
        logits.dtype() == mx::bfloat16 && mx::default_device() == mx::Device::gpu;
    const bool eligible = decode && rows <= flash_mtp::max_trunk_batch_rows && router_supported;
    const bool prefill_select = !decode && rows >= 16 && router_supported &&
        flash_decode_moe::prefill_router_qualified(experts, k, model.normalize_top_k);
    auto [selected, scores] = [&] {
        if (prefill_select) {
            return flash_decode_moe::select_top_k(logits, k, true, model.normalize_top_k);
        }
        if (eligible && flash_decode_moe::flag("VESPERFORGE_FLASH_FUSED_ROUTER_SOFTMAX",
                                                model.scoped_batch_defaults)) {
            return flash_decode_moe::select_top_k(logits, k, true);
        }
        const auto probabilities = mx::softmax(logits, -1, true);
        if (eligible && flash_decode_moe::flag("VESPERFORGE_FLASH_EXACT_ROUTER_SELECT", model.scoped_batch_defaults)) {
            return flash_decode_moe::select_top_k(probabilities, k);
        }
        auto candidates = mx::argpartition(probabilities, experts - k, -1);
        auto ids = mx::slice(candidates, {0, experts - k}, {rows, experts});
        return std::pair{ids, mx::take_along_axis(probabilities, ids, -1)};
    }();
    if (model.normalize_top_k && !prefill_select) {
        scores = scores / mx::sum(scores, -1, true);
    }

    // A rotated bank reads its inputs in the rotated basis: gate and up rotate x before the
    // gather, down rotates the activations. The router and the shared expert read x.
    const auto routed = prefix + ".switch_mlp";
    const oqh::Bank* rotation = model.weights.rotation(routed);
    const auto rotate_input = [&](const std::shared_ptr<const oqh::Mask>& mask) {
        return mask ? oqh::fwht(x, *mask) : x;
    };
    const Array x_gate = rotation ? rotate_input(rotation->gate) : x;
    const bool shared_input = !rotation || rotation->up == rotation->gate;
    const std::optional<Array> separate_up = shared_input ? std::nullopt
                                                         : std::optional{rotate_input(rotation->up)};
    const Array& x_up = separate_up ? *separate_up : x_gate;

    const auto shared = prefix + ".shared_expert";
    const bool fuse_shared = !w.has_fast_mlp(shared);
    const auto compute_shared = [&] {
        std::optional<precision::Scope> exact_shared;
        if (precision::detail::active != nullptr &&
            precision::current().phase == precision::Phase::decode &&
            precision::current().has(precision::c_verify_nax_qmv)) {
            auto ctx = precision::current();
            ctx.plan &= ~precision::c_verify_nax_qmv;
            exact_shared.emplace(ctx);
        }
        auto up = w.linear(x, shared + ".up_proj", exact_lanes);
        auto gate = w.linear(x, shared + ".gate_proj", exact_lanes);
        auto activated = !decode && rows >= 16 ? flash_decode_moe::prefill_swiglu(gate, up)
                                               : silu(gate) * up;
        auto down_sh = w.linear(activated, shared + ".down_proj", exact_lanes);
        const auto selector_name = prefix + ".shared_expert_gate";
        auto selector = exact_lanes ? w.linear(x, selector_name, true) : w.linear_rows(x, selector_name);
        return std::pair{std::move(down_sh), std::move(selector)};
    };
    const auto add_shared = [&](const Array& mixed) {
        auto [down_sh, selector] = compute_shared();
        return mixed + mx::sigmoid(selector) * down_sh;
    };

    std::optional<Array> fused;
    bool fused_shared = false;
    const bool union_decode = decode != nullptr || precision::current().phase == precision::Phase::decode;
    if (decode && rows <= 8 && flash_decode_moe::supported_top_k(k, experts) && shared_input &&
        x.dtype() == mx::bfloat16 && scores.dtype() == x.dtype() && mx::default_device() == mx::Device::gpu) {
        const auto& bound = decode->plans.get(precision::current().effective(), [&] {
            return flash_decode_moe::make_plan(
                w, prefix, !flash_decode_moe::flag("VESPERFORGE_FLASH_DECODE_MOE_FULL_BINDINGS"));
        });
        if (bound && bound->hidden == hidden && bound->experts == experts) {
            const auto& plan = *bound;
            fused_shared = fuse_shared && plan.fuse_shared() &&
                (!plan.dense_selector || rows == 1 || (exact_lanes && rows <= 8));
            const Array* x_routed = (rotation && rotation->gate) ? &x_gate : nullptr;
            auto act = flash_decode_moe::activate(plan, x, selected, fused_shared, x_routed);
            std::optional<Array> rotated_act;
            if (rotation && rotation->down) {
                rotated_act = oqh::fwht(act, *rotation->down, k * plan.intermediate);
            }
            fused = flash_decode_moe::combine(plan, act, selected, scores, fused_shared,
                                              rotated_act ? &*rotated_act : nullptr);
            ++flash_decode_moe::counts.layers;
            flash_decode_moe::counts.alias_layers += plan.aliases;
            if (!flash_decode_moe::flag("VESPERFORGE_FLASH_DECODE_MOE_VERIFY")) {
                return fused_shared ? *fused : add_shared(*fused);
            }
        }
    }

    if (!fused && rows >= 2 && rows <= (hidden == 2560 ? 204 : 127) &&
        (!union_decode || rows > 8) &&
        flash_moe_epilogue::supported_geometry(hidden, k) &&
        x.dtype() == mx::bfloat16 && scores.dtype() == x.dtype() &&
        mx::default_device() == mx::Device::gpu &&
        flash_decode_moe::flag("VESPERFORGE_FLASH_UNION_MOE", true)) {
        auto plan = flash_decode_moe::make_routed_plan(w, prefix);
        if (plan && plan->hidden == hidden && plan->experts == experts &&
            flash_decode_moe::union_qualified(*plan, k, rows, union_decode)) {
            auto down = flash_decode_moe::affine_union_down(
                *plan, x_gate, x_up, selected, rotation ? rotation->down.get() : nullptr);
            auto [shared_down, selector] = compute_shared();
            if (flash_moe_epilogue::shared_requested() && shared_down.dtype() == mx::bfloat16 &&
                selector.dtype() == mx::bfloat16 && selector.size() >= 8) {
                return flash_decode_moe::combine_unsorted_add_shared(down, scores, shared_down, selector);
            }
            return flash_decode_moe::combine_unsorted(down, scores) + mx::sigmoid(selector) * shared_down;
        }
    }

    auto input_gate = mx::expand_dims(x_gate, std::vector<int>{1, 2});
    auto input_up = shared_input ? input_gate : mx::expand_dims(x_up, std::vector<int>{1, 2});
    auto ids = selected;
    const bool sort = rows * k >= 64;
    const bool use_epilogue = sort &&
        flash_moe_epilogue::eligible(x, scores, k) &&
        flash_moe_epilogue::available(hidden, k);
    std::optional<Array> inverse;
    std::optional<Array> activated;
    std::optional<Array> routed_down;
    if (sort) {
        const auto maps = [&] {
            if (!decode && rows > 8) {
                if (auto counted = glm_prefill_moe::route_maps(selected, experts)) {
                    return *counted;
                }
            }
            if (!use_epilogue) {
                return glm_prefill_moe::stock_route_maps(selected);
            }
            auto flat = mx::reshape(selected, {-1});
            auto order = mx::argsort(flat);
            auto [row_map, inv] = flash_moe_epilogue::invert_order(order, k);
            return glm_prefill_moe::RouteMaps{mx::take(flat, order, 0), row_map, inv};
        }();
        ids = maps.sorted_ids;
        inverse = maps.inverse;
        const auto& row_map = maps.row_map;
        if (model.prefill_gate_up && x.dtype() == mx::bfloat16 && shared_input) {
            if (flash_prefill_seg::supports_rows(rows, int64_t{rows} * k, experts)) {
                const oqh::Mask* down_mask = rotation ? rotation->down.get() : nullptr;
                routed_down = flash_prefill_seg::routed(w, routed, x_gate, ids, row_map, down_mask);
            }
            if (!routed_down && flash_prefill_moe::supports_rows(rows)) {
                activated = flash_prefill_moe::activate(w, routed, x_gate, ids, row_map);
            }
        }
        if (!activated && !routed_down) {
            input_gate = mx::expand_dims(mx::take(x_gate, row_map, 0), 1);
            input_up = shared_input ? input_gate : mx::expand_dims(mx::take(x_up, row_map, 0), 1);
        }
    }
    if (!activated && !routed_down) {
        auto up = w.expert(input_up, ids, routed + ".up_proj", sort);
        auto gate = w.expert(input_gate, ids, routed + ".gate_proj", sort);
        activated = silu(gate) * up;
    }
    if (activated && rotation && rotation->down) {
        activated = oqh::fwht(*activated, *rotation->down);
    }
    auto down = routed_down ? *routed_down : w.expert(*activated, ids, routed + ".down_proj", sort);
    const bool want_shared = !fused || fused_shared;
    auto result = [&] {
        if (want_shared && inverse && use_epilogue && flash_moe_epilogue::shared_requested() &&
            down.dtype() == mx::bfloat16 && down.shape(-1) == hidden) {
            auto [shared_down, selector] = compute_shared();
            if (flash_moe_epilogue::shared_eligible(down, *inverse, scores, shared_down, selector)) {
                return flash_moe_epilogue::combine_sorted_add_shared(
                    down, *inverse, scores, shared_down, selector);
            }
            auto mixed = flash_moe_epilogue::combine_sorted(down, *inverse, scores);
            return mixed + mx::sigmoid(selector) * shared_down;
        }
        auto mixed = [&] {
            if (inverse && use_epilogue && down.dtype() == mx::bfloat16 &&
                down.shape(-1) == hidden) {
                return flash_moe_epilogue::combine_sorted(down, *inverse, scores);
            }
            if (inverse) {
                down = mx::take(down, *inverse, 0);
            }
            return mx::sum(mx::reshape(down, {rows, k, hidden}) * mx::expand_dims(scores, -1), -2);
        }();
        return want_shared ? add_shared(mixed) : mixed;
    }();
    if (fused) {
        if (!mx::array_equal(*fused, result).item<bool>()) {
            throw std::runtime_error("Flash decode MoE differs from stock MLX");
        }
        ++flash_decode_moe::counts.verified_layers;
        return fused_shared ? *fused : add_shared(*fused);
    }
    return result;
}

Array embed_vision(Array x, std::span<const VisionSpan> spans) {
    const int rows = x.shape(0);
    const int width = x.shape(1);
    for (const auto& span : spans) {
        const auto& image = vf_vision_embedding_array(span.embedding);
        const int start = static_cast<int>(span.first_row);
        const int count = static_cast<int>(span.rows);
        const int offset = static_cast<int>(span.offset);
        if (image.ndim() != 2 || image.shape(1) != width || start + count > image.shape(0)
            || offset + count > rows) {
            throw std::runtime_error("image embedding shape does not fit text prompt");
        }
        auto piece = mx::slice(image, {start, 0}, {start + count, width});
        x = mx::slice_update(x, mx::astype(piece, x.dtype()), {offset, 0}, {offset + count, width});
    }
    return x;
}

Array embedding(const Weights& weights, std::span<const uint32_t> ids,
                std::span<const VisionSpan> spans, const std::string& name, int stream_count) {
    auto x = embed_vision(weights.embedding(ids, name), spans);
    return stream_count == 1 ? x : mx::tile(x, {1, stream_count});
}

Array glm_embedding(const Model& model, std::span<const uint32_t> ids,
                    std::span<const VisionSpan> spans = {}) {
    if (model.glm_embedding) {
        return embed_vision(glm_mmap_embed::lookup(model.glm_embedding, ids, glm53::vocabulary), spans);
    }
    return embedding(model.weights, ids, spans, std::string(glm53::trunk) + "embed_tokens", 1);
}

// One plain trunk step of a session whose Flash MTP head follows the trunk.
struct FlashFold {
    Session* session;
    Array hidden;                      // [rows, 4 x hidden] residual streams before the final mixer
    std::span<const uint32_t> tokens;  // the step's input tokens
    int32_t last_position;             // trunk position of the step's last row
    bool decoding;
};

// Fold every committed (hidden[t], token[t + 1]) pair of plain trunk steps into the
// head caches. The pairs of all sessions share one fuse, one attention hyper
// connection and one K/V/index projection; each session then appends its own rows at
// its own head positions. Nothing past the cache inputs is built.
void flash_mtp_observe(const Model& model, std::span<const FlashFold> folds, bool bulk = false) {
    const auto& w = model.weights;
    const auto& layout = *model.flash_mtp;
    struct Piece {
        flash_mtp::State* head;
        int offset;
        int count;
    };
    std::vector<flash_mtp::ObserveRows> hidden_parts;
    std::vector<Array> token_parts;
    std::vector<Piece> pieces;
    std::vector<flash_mtp::State*> heads;
    int total = 0;
    for (const auto& fold : folds) {
        auto& head = *fold.session->flash_mtp;
        if (!head.valid) {
            continue;
        }
        const int count = fold.hidden.shape(0);
        const Array ids(fold.tokens.data(), {count}, mx::uint32);
        int pairs = 0;
        if (head.pending && !head.consumed) {
            hidden_parts.push_back({fold.hidden, head.pending});
            token_parts.push_back(ids);
            pairs = count;
        } else if (count > 1) {
            hidden_parts.push_back({fold.hidden, std::nullopt});
            token_parts.push_back(mx::slice(ids, {1}, {count}));
            pairs = count - 1;
        }
        if (pairs > 0) {
            pieces.push_back({&head, total, pairs});
            total += pairs;
        }
        head.pending = flash_mtp::own_row(fold.hidden, count - 1);
        head.pending_position = fold.last_position;
        head.consumed = false;
        head.copy.append(fold.tokens);
        if (layout.shortlist) {
            const int32_t first = fold.last_position - count + 1;
            if (fold.decoding) head.shortlist.commit(fold.tokens, first);
            else head.shortlist.prefill(fold.tokens, first);
        }
        heads.push_back(&head);
    }
    if (total > 0) {
        const auto fused = [&] {
            if (!bulk || total < 64) {
                auto hidden = flash_mtp::concatenate_observe_rows(hidden_parts);
                auto tokens = token_parts.size() == 1 ? token_parts.front() : mx::concatenate(token_parts, 0);
                return flash_mtp::fuse(w, layout, embedding_name, hidden, tokens);
            }
            auto tokens = token_parts.size() == 1 ? token_parts.front() : mx::concatenate(token_parts, 0);
            auto embedded = w.embedding(tokens, embedding_name);
            auto hidden_norm = flash_mtp::centered_norm_cohort(
                hidden_parts, w.get(layout.root + ".pre_fc_norm_hidden.weight"), embedded.dtype(), true);
            return flash_mtp::project_observed_rows(w, layout, embedded, hidden_norm);
        }();
        const auto attn = layout.layer + ".attn_hyper_connection";
        const bool use_bulk = bulk && fused.shape(0) >= 64 && fused.dtype() == mx::bfloat16;
        auto normed = use_bulk ? flash_hc_bulk::normalize(fused, w.get(attn + ".hc_norm.weight"))
                               : hc_norm(fused, w.get(attn + ".hc_norm.weight"));
        auto mixed = hc_mix(w, attn, normed, false, use_bulk);
        const auto inputs = flash_mtp::cache_inputs(w, layout, mixed);
        for (const auto& piece : pieces) {
            flash_mtp::append_cache(w, layout, model.rotary, *piece.head, inputs, piece.offset, piece.count);
        }
    }
    std::vector<Array> roots;
    for (const auto* head : heads) {
        flash_mtp::retain(roots, *head);
    }
    if (!roots.empty()) {
        vf::async_eval(std::move(roots));
    }
}

// Sampled single-lane readout, set for one decode call by vf_text_decode_sampled. Without it
// every single-lane readout is the greedy device argmax of read_text_scores.
struct SampledReadout {
    sampling::Params params;
    std::span<const uint32_t> mask;
    std::span<const uint32_t> seen;
};
thread_local const SampledReadout* sampled_readout = nullptr;
thread_local SampledReadout sampled_readout_storage{};
thread_local std::vector<uint32_t> sampled_readout_mask;
thread_local std::vector<uint32_t> sampled_readout_seen;

template <class Eval>
uint32_t read_scores(const Array& scores, std::span<float> logits, Eval&& eval) {
    if (sampled_readout) {
        return sampling::read_sampled(scores, sampled_readout->params, sampled_readout->mask,
                                      sampled_readout->seen, logits, std::forward<Eval>(eval));
    }
    return read_text_scores(scores, logits, std::forward<Eval>(eval));
}

inline uint32_t read_scores(const Array& scores, std::span<float> logits) {
    return read_scores(scores, logits, [](const auto&... outputs) { mx::eval(outputs...); });
}

// `next_table` is the first table that a prefill chunk has not read. A resumed chunk can be past
// both tables, and then no read may start for it.
dsv41::EngramBatchInput deepseek_engram(
    const Model& model, std::span<const DeepSeekEngramLane> lanes, bool prefill = false, size_t next_table = 0) {
    std::function<void()> prefetch_decode;
    if (model.deepseek_prefetch != nullptr) {
        if (prefill) {
            if (next_table < model.deepseek->config.engram_layers.size()) {
                model.deepseek_prefetch(model.deepseek_reader, static_cast<uint32_t>(next_table), lanes.data(),
                                        lanes.size(), true);
            }
        } else {
            prefetch_decode = [&model, lanes] {
                model.deepseek_prefetch(model.deepseek_reader, 0, lanes.data(), lanes.size(), false);
            };
        }
    }
    return {{}, [&model, caller_lanes = lanes, prefill](int, int table, std::span<const size_t> caller_by_lane)
            -> std::optional<dsv41::EngramLayerInput> {
        auto lanes = caller_lanes;
        if (lanes.empty()) {
            throw std::invalid_argument("missing DeepSeek Engram lanes");
        }
        std::vector<DeepSeekEngramLane> ordered;
        if (!caller_by_lane.empty()) {
            ordered.reserve(caller_by_lane.size());
            for (size_t caller : caller_by_lane) ordered.push_back(caller_lanes[caller]);
            lanes = ordered;
        }
        const auto& cfg = model.deepseek->config;
        int rows = 0;
        for (const auto& lane : lanes) {
            if (lane.rows == 0 || lane.rows > static_cast<size_t>(INT_MAX - rows)) {
                throw std::invalid_argument("invalid DeepSeek Engram lane length");
            }
            rows += static_cast<int>(lane.rows);
        }
        const int width = cfg.engram_n_cols * cfg.engram_head_dim;
        std::vector<uint8_t> mask(rows);
        std::array<char, 512> error{};
        if (model.deepseek_engram_bits > 0) {
            const int bits = static_cast<int>(model.deepseek_engram_bits);
            const int group_size = static_cast<int>(model.deepseek_engram_group_size);
            if ((bits != 2 && bits != 4 && bits != 8) ||
                (group_size != 32 && group_size != 64 && group_size != 128) ||
                width % group_size != 0 || width * bits % 32 != 0) {
                throw std::invalid_argument("invalid affine DeepSeek Engram format");
            }
            const int packed_cols = width * bits / 32;
            const int groups = width / group_size;
            const size_t scale_bytes = static_cast<size_t>(rows) * groups * sizeof(uint16_t);
            Array weights(mx::allocator::malloc(static_cast<size_t>(rows) * packed_cols * sizeof(uint32_t)),
                          {rows, packed_cols}, mx::uint32);
            Array scales(mx::allocator::malloc(scale_bytes), {rows, groups}, mx::bfloat16);
            Array biases(mx::allocator::malloc(scale_bytes), {rows, groups}, mx::bfloat16);
            if (!model.deepseek_read(model.deepseek_reader, table, lanes.data(), lanes.size(), prefill,
                                     weights.data<uint8_t>(), scales.data<uint8_t>(), biases.data<uint8_t>(),
                                     mask.data(), error.data(), error.size())) {
                throw std::runtime_error(error.data());
            }
            return dsv41::EngramLayerInput{
                .token_mask = Array(mask.data(), {rows}, mx::bool_),
                .affine_weights = std::move(weights),
                .affine_scales = std::move(scales),
                .affine_biases = std::move(biases),
                .affine_bits = bits,
                .affine_group_size = group_size,
            };
        }
        const size_t weight_bytes = static_cast<size_t>(rows) * width;
        Array weights(mx::allocator::malloc(weight_bytes), {rows, width}, mx::uint8);
        Array scales(mx::allocator::malloc(weight_bytes / 32), {rows, width / 32}, mx::uint8);
        if (!model.deepseek_read(model.deepseek_reader, table, lanes.data(), lanes.size(), prefill,
                                 weights.data<uint8_t>(), scales.data<uint8_t>(), nullptr,
                                 mask.data(), error.data(), error.size())) {
            throw std::runtime_error(error.data());
        }
        return dsv41::EngramLayerInput{
            .fp8_weights = std::move(weights),
            .ue8m0_scales = std::move(scales),
            .token_mask = Array(mask.data(), {rows}, mx::bool_),
        };
    }, {}, std::move(prefetch_decode)};
}

void deepseek_validate(const Session& state, std::span<const uint32_t> tokens,
                       const int32_t* positions, bool packed_positions) {
    const auto& session = *state.deepseek;
    const auto vocab = static_cast<uint32_t>(session.config.vocab_size);
    session.check_capacity(static_cast<int>(tokens.size()));
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] >= vocab || (positions &&
            positions[i * (packed_positions ? 3 : 1)] != session.cursor + static_cast<int>(i))) {
            throw std::invalid_argument("invalid DeepSeek token or position");
        }
    }
}

DeepSeekEngramLane deepseek_lane(const dsv41::Session& session, std::span<const int32_t> tokens) {
    return {tokens.data(), tokens.size(), session.eng_hist.data(), session.eng_hist_image.data()};
}

std::vector<uint8_t> deepseek_image_mask(const Model& model, std::span<const int32_t> tokens) {
    std::vector<uint8_t> mask;
    if (std::find(tokens.begin(), tokens.end(), model.deepseek_image_token) != tokens.end()) {
        mask.reserve(tokens.size());
        for (int32_t token : tokens) {
            mask.push_back(token == model.deepseek_image_token);
        }
    }
    return mask;
}

inline bool deepseek_plan_supported(precision::Plan plan, bool prefill = false) {
    const auto allowed = prefill ? precision::ds41_prefill_nax : precision::exact;
    return (plan & ~allowed) == precision::exact;
}

void deepseek_forward(Session& state, std::span<const uint32_t> ids, const int32_t* positions,
                      std::span<const VisionSpan> vision, std::span<float> logits, uint32_t* seed,
                      bool decoding) {
    if (ids.empty() || (decoding && ids.size() != 1)) {
        throw std::invalid_argument("invalid DeepSeek forward length");
    }
    if (decoding && !vision.empty()) {
        throw std::invalid_argument("DeepSeek decode requires text tokens");
    }
    deepseek_validate(state, ids, positions, true);
    const auto plan = precision::current().effective();
    auto& session = *state.deepseek;
    std::vector<int32_t> tokens(ids.begin(), ids.end());
    const auto lane = deepseek_lane(session, tokens);
    const auto engram = deepseek_engram(state.model, {&lane, 1}, !decoding);
    auto image_mask = deepseek_image_mask(state.model, tokens);
    if (!decoding && (!vision.empty() || session.is_multimodal())) {
        if (plan != precision::exact) {
            throw std::invalid_argument("DeepSeek multimodal prefill requires exact precision plan");
        }
        Array emb = embed_vision(dsv41::embed_tokens(*state.model.deepseek, tokens), vision);
        const bool emit = seed != nullptr;
        Array scores = dsv41::forward_prefill_multimodal(
            *state.model.deepseek, session, tokens, emb,
            image_mask.empty() ? nullptr : &image_mask, &engram, plan, emit);
        state.deepseek_copy.reset();
        state.copy_streak_active = false;
        if (seed) {
            *seed = read_scores(scores, logits);
        }
        return;
    }
    std::vector<dsv41::Session*> sessions{&session};
    Array scores(0.0f);
    if (decoding) {
        const bool maintain_dspark = !session.is_multimodal() && deepseek_dspark_maintain(*state.model.deepseek);
        dsv41::forward_decode_batch(*state.model.deepseek, sessions, tokens,
                                   image_mask.empty() ? nullptr : &image_mask, &engram,
                                   plan, scores, maintain_dspark);
    } else {
        std::vector<Array> result;
        const bool emit = seed != nullptr;
        const bool flush = emit || session.active_turn || session.active_step;
        dsv41::forward_prefill_cohort(*state.model.deepseek, sessions,
            {{.tokens = tokens, .is_image = std::move(image_mask), .flush_cone = flush, .emit_logits = emit,
              // The text before the first image of a prompt runs here.
              .replay_others = false}},
                                     &engram, plan, state.model.deepseek_cone, result);
        scores = std::move(result.front());
    }
    if (seed) {
        *seed = dsv41::profile_decode_readout(session, [&] { return read_scores(scores, logits); });
    } else if (decoding) {
        dsv41::profile_decode_readout(session, [&] { mx::eval(scores); });
    }
    state.deepseek_copy_window = {};
    state.deepseek_dspark_budget = {};
    state.copy_streak_active = false;
    if (state.deepseek_copy && !session.is_multimodal()) {
        state.deepseek_copy->append(ids);
    }
}

void inkling2_validate(const Session& state, std::span<const uint32_t> tokens,
                      const int32_t* positions, size_t stride) {
    const auto& session = *state.inkling2;
    const auto vocab = static_cast<uint32_t>(session.config().unpadded_vocab_size);
    const size_t position = session.position();
    const size_t capacity = state.context_len > 0 ? state.context_len : state.model.max_context;
    if (tokens.empty() || position > capacity || tokens.size() > capacity - position) {
        throw std::invalid_argument("invalid Inkling 2 input length");
    }
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] >= vocab || (positions && positions[i * stride] != static_cast<int32_t>(position + i))) {
            throw std::invalid_argument("invalid Inkling 2 token or position");
        }
    }
}

void inkling2_forward(Session& state, std::span<const uint32_t> ids, const int32_t* positions,
                     std::span<const VisionSpan> vision, std::span<float> logits, uint32_t* seed,
                     bool decoding) {
    inkling2_validate(state, ids, positions, 3);
    const auto plan = precision::current().effective();
    if ((plan & ~(precision::c_verify_nax_sdpa | precision::k_inkling2_rot4_kv)) != precision::exact ||
        (decoding && ids.size() != 1)) {
        throw std::invalid_argument("invalid Inkling 2 decode length or precision plan");
    }
    if (decoding && !vision.empty()) {
        throw std::invalid_argument("Inkling 2 decode requires text tokens");
    }
    std::vector<int32_t> tokens(ids.begin(), ids.end());
    const auto& model = *state.model.inkling2;
    auto& session = *state.inkling2;
    const bool want_readout = seed != nullptr;
    if (!decoding && (!vision.empty() || session.is_multimodal())) {
        if (state.inkling2_dflash2) {
            state.inkling2_dflash2->invalidate();
            session.clear_external_taps();
        }
        Array emb = embed_vision(inkling2::embed_tokens_norm(model, tokens), vision);
        const auto scores = inkling2::forward_prefill_multimodal(
            model, session, tokens, emb, precision::exact, false, 0, want_readout);
        if (seed) *seed = read_scores(scores, logits);
        return;
    }
    const int start_pos = session.position();
    std::vector<inkling2::Inkling2Session*> sessions{&session};
    const auto scores = decoding
        ? inkling2::forward_decode_batch(model, sessions, tokens, plan)
        : inkling2::forward_prefill(model, session, tokens,
                                    precision::for_phase(plan, precision::Phase::prefill),
                                    false, 0, want_readout);
    if (state.inkling2_dflash2 && state.inkling2_dflash2->valid) {
        int valid_tail = 0;
        auto ext_taps = session.take_external_taps(&valid_tail);
        state.inkling2_dflash2->commit_taps(
            std::move(ext_taps), start_pos, static_cast<int>(tokens.size()), !decoding, valid_tail);
        if (!state.inkling2_dflash2->valid) {
            session.clear_external_taps();
        }
    }
    if (state.history_copy) state.history_copy->append(ids);
    if (seed) *seed = read_scores(scores, logits);
}

void nemochonk_validate(const Session& state, std::span<const uint32_t> tokens,
                        const int32_t* positions, size_t stride) {
    const auto& model = *state.model.nemochonk;
    const auto& session = *state.nemochonk;
    const auto vocab = static_cast<uint32_t>(model.cfg.vocab_size);
    const size_t position = static_cast<size_t>(session.position);
    const size_t capacity = state.context_len > 0 ? static_cast<size_t>(state.context_len) : state.model.max_context;
    if (tokens.empty() || position > capacity || tokens.size() > capacity - position) {
        throw std::invalid_argument("invalid NemoChonk input length");
    }
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] >= vocab || (positions && positions[i * stride] != static_cast<int32_t>(position + i))) {
            throw std::invalid_argument("invalid NemoChonk token or position");
        }
    }
}

void nemochonk_forward(Session& state, std::span<const uint32_t> ids, const int32_t* positions,
                       std::span<float> logits, uint32_t* seed, bool decoding) {
    nemochonk_validate(state, ids, positions, 3);
    const auto plan = precision::current().effective();
    if (plan != precision::exact || (decoding && ids.size() != 1)) {
        throw std::invalid_argument("invalid NemoChonk decode length or precision plan");
    }
    const auto& model = *state.model.nemochonk;
    std::array<nemochonk::NemoChonkSession*, 1> sessions{&*state.nemochonk};
    const auto scores = decoding
        ? nemochonk::forward_decode_batch(model, sessions, ids)
        : nemochonk::forward_prefill(model, *state.nemochonk, ids, false, seed != nullptr);
    if (seed) *seed = read_scores(scores, logits);
}

void ernie55_validate(const Session& state, std::span<const uint32_t> tokens,
                      const int32_t* positions, size_t stride) {
    const auto& session = *state.ernie55;
    const auto vocab = static_cast<uint32_t>(session.model.config.vocab_size);
    const size_t position = session.position();
    const size_t capacity = state.context_len > 0 ? state.context_len : state.model.max_context;
    if (tokens.empty() || position > capacity || tokens.size() > capacity - position) {
        throw std::invalid_argument("invalid ERNIE 5.5 input length");
    }
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] >= vocab || (positions && positions[i * stride] != static_cast<int32_t>(position + i))) {
            throw std::invalid_argument("invalid ERNIE 5.5 token or position");
        }
    }
}

void ernie55_forward(Session& state, std::span<const uint32_t> ids, const int32_t* positions,
                     std::span<float> logits, uint32_t* seed, bool decoding) {
    ernie55_validate(state, ids, positions, 3);
    const auto plan = precision::current().effective();
    if ((plan & ~precision::c_ernie55_prefill) != precision::exact || (decoding && ids.size() != 1)) {
        throw std::invalid_argument("invalid ERNIE 5.5 decode length or precision plan");
    }
    std::vector<int32_t> tokens(ids.begin(), ids.end());
    std::vector<ernie55::Ernie55Session*> sessions{&*state.ernie55};
    const auto& model = *state.model.ernie55;
    const auto scores = decoding
        ? ernie55::forward_decode_batch(model, sessions, tokens, precision::for_phase(plan, precision::Phase::decode),
                                        (precision::current().plan & precision::c_ernie55_prefill) == 0)
        : ernie55::forward_prefill(model, *state.ernie55, tokens,
                                  plan & ~precision::c_ernie55_prefill, false,
                                  !(plan & precision::c_ernie55_prefill), seed != nullptr);
    if (state.history_copy) state.history_copy->append(ids);
    if (seed) *seed = read_scores(scores, logits);
}

void bailing_validate(const Session& state, std::span<const uint32_t> tokens,
                      const int32_t* positions, size_t stride) {
    const auto& session = *state.bailing;
    const auto vocab = static_cast<uint32_t>(session.config().vocab_size);
    const size_t position = session.position();
    const size_t rope_pos = static_cast<size_t>(session.rope_pos());
    const size_t capacity = state.context_len > 0 ? state.context_len : state.model.max_context;
    if (tokens.empty() || position > capacity || tokens.size() > capacity - position ||
        rope_pos > capacity || tokens.size() > capacity - rope_pos) {
        throw std::invalid_argument("invalid Bailing input length");
    }
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] >= vocab || (positions && positions[i * stride] != static_cast<int32_t>(rope_pos + i))) {
            throw std::invalid_argument("invalid Bailing token or position");
        }
    }
}

void bailing_forward(Session& state, std::span<const uint32_t> ids, const int32_t* positions,
                     std::span<const VisionSpan> vision, std::span<float> logits, uint32_t* seed,
                     bool decoding) {
    const auto& model = *state.model.bailing;
    auto& session = *state.bailing;
    const auto plan = precision::current().effective();
    const bool multimodal_prefill = !decoding && (!vision.empty() || session.is_multimodal());
    if (multimodal_prefill) {
        const auto& cfg = model.config;
        const uint32_t vocab = static_cast<uint32_t>(cfg.vocab_size);
        const size_t capacity = state.context_len > 0 ? state.context_len : state.model.max_context;
        if (plan != precision::exact || !positions || ids.empty() ||
            static_cast<size_t>(session.position()) > capacity ||
            ids.size() > capacity - static_cast<size_t>(session.position())) {
            throw std::invalid_argument("invalid Bailing multimodal prefill arguments");
        }
        int next_rope_pos = session.rope_pos();
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] >= vocab) {
                throw std::invalid_argument("invalid Bailing token");
            }
            const int32_t pt = positions[i * 3 + 0];
            const int32_t ph = positions[i * 3 + 1];
            const int32_t pw = positions[i * 3 + 2];
            const int32_t hi = std::max({pt, ph, pw});
            if (pt < 0 || ph < 0 || pw < 0 || hi >= cfg.max_position_embeddings) {
                throw std::invalid_argument("invalid Bailing 3D position");
            }
            next_rope_pos = std::max(next_rope_pos, hi + 1);
        }
        std::vector<int32_t> tokens(ids.begin(), ids.end());
        Array emb = embed_vision(bailing::embed_tokens(model, tokens), vision);
        const auto scores = bailing::forward_prefill_multimodal(
            model, session, emb, positions, next_rope_pos, plan, false, seed != nullptr);
        state.bailing_copy.reset();
        if (seed) *seed = read_scores(scores, logits);
        return;
    }

    if (!vision.empty()) {
        throw std::invalid_argument("Bailing decode requires text tokens");
    }
    bailing_validate(state, ids, positions, 3);
    if ((plan & ~precision::c_bailing_prefill) != precision::exact ||
        (decoding && ids.size() != 1)) {
        throw std::invalid_argument("invalid Bailing decode length or precision plan");
    }
    std::vector<int32_t> tokens(ids.begin(), ids.end());
    std::vector<bailing::BailingSession*> sessions{&session};
    const auto scores = decoding
        ? bailing::forward_decode_batch(model, sessions, tokens, plan)
        : bailing::forward_prefill(model, session, tokens, plan, false, seed != nullptr);
    state.append_bailing_copy(ids);
    if (seed) *seed = read_scores(scores, logits);
}

template <class DFlashSession>
std::optional<int> prepare_dflash_capture_total(
    DFlashSession& df, const int32_t* position_ids, int rows, bool decoding) {
    if (!df.valid || !df.model) {
        return std::nullopt;
    }
    if (rows <= 0 || !position_ids) {
        df.invalidate();
        return std::nullopt;
    }
    const int chunk_start = position_ids[0];
    if (chunk_start < 0 || chunk_start + rows > df.model->config.max_position_embeddings) {
        df.invalidate();
        return std::nullopt;
    }
    for (int r = 0; r < rows; ++r) {
        if (position_ids[3 * r] != chunk_start + r) {
            df.invalidate();
            return std::nullopt;
        }
    }
    if (chunk_start < df.state.committed_length() ||
        (df.state.valid_count != 0 && chunk_start != df.state.committed_length())) {
        df.invalidate();
        return std::nullopt;
    }
    if constexpr (requires { df.clear_pending(); }) {
        df.clear_pending();
    } else {
        df.pending_draft.clear();
        df.pending_position = -1;
    }
    int total_prompt = chunk_start + rows;
    if (!decoding && df.expected_prompt_tokens > 0) {
        if (chunk_start >= df.expected_prompt_tokens) {
            df.expected_prompt_tokens = 0;
        } else {
            total_prompt = df.expected_prompt_tokens;
        }
    }
    return total_prompt;
}

void forward(Session& session, std::span<const uint32_t> tokens, const int32_t* position_ids,
             std::span<const VisionSpan> vision, std::span<float> logits, size_t vocab_size,
             uint32_t* token_id, bool decoding = false,
             bool group_prefill = false,
             glm_schedule::Decode* glm_decode = nullptr,
             bool allow_fast_weights = true) {
    const auto& model = session.model;
    if (model.inkling2) {
        inkling2_forward(session, tokens, position_ids, vision, logits, token_id, decoding);
        return;
    }
    if (model.nemochonk) {
        if (!vision.empty()) throw std::invalid_argument("NemoChonk sessions require text tokens");
        nemochonk_forward(session, tokens, position_ids, logits, token_id, decoding);
        return;
    }
    if (model.ernie55) {
        if (!vision.empty()) throw std::invalid_argument("ERNIE 5.5 sessions require text tokens");
        ernie55_forward(session, tokens, position_ids, logits, token_id, decoding);
        return;
    }
    if (model.bailing) {
        bailing_forward(session, tokens, position_ids, vision, logits, token_id, decoding);
        return;
    }
    if (model.deepseek) {
        if (!deepseek_plan_supported(precision::current().effective(), !decoding)) {
            throw std::invalid_argument("unsupported DeepSeek precision plan");
        }
        deepseek_forward(session, tokens, position_ids, vision, logits, token_id, decoding);
        return;
    }
    const auto& weights = model.weights;
    const int rows = static_cast<int>(tokens.size());
    const bool use_fast_weights = precision::detail::active
        ? (precision::current().effective() & precision::w_mask) != 0
        : allow_fast_weights;
    const DecodeHotWeightsScope hot(weights, decoding && !model.dense_27b, rows, use_fast_weights);
    if (model.glm) {
        std::optional<mx::config::ScopedUpdate> tf32;
        glm_exact_fp32_scope(tf32);
        auto input = glm_embedding(model, tokens, vision);
        std::optional<Array> raw;
        auto* head = session.glm_mtp_state && session.glm_mtp_state->valid && !session.fold_suppressed
            ? &*session.glm_mtp_state : nullptr;
        auto last = glm53::forward(model.weights, *model.glm, session.glm, input,
                                   glm_decode, decoding, head ? &raw : nullptr);
        if (token_id) {
            auto scores = weights.linear(last, "lm_head");
            if (scores.size() != vocab_size) {
                throw std::runtime_error("invalid GLM vocabulary size");
            }
            ++glm_schedule::counts.readout_sync;
            if (glm_decode && glm_decode->grouped()) {
                *token_id = read_scores(scores, logits, [&](const auto&... outputs) {
                    glm_decode->readout(outputs...);
                });
            } else {
                *token_id = read_scores(scores, logits);
            }
        }
        if (head && raw) {
            glm_mtp::observe(weights, *head, *raw,
                             vision.empty() ? input : glm_embedding(model, tokens),
                             tokens.front());
        }
        return;
    }
    auto x = embedding(weights, tokens, vision, embedding_name, model.stream_count());
    if ((decoding || rows <= 16) && !model.dense_27b) {
        for (size_t i = 0; i < model.layers.size(); ++i) {
            if (model.layers[i].has_ple) {
                if (const auto& src = model.ple_source(i); src && src.prefetch) {
                    ple_detail::prefetch(weights, model.layers[i].prefix, tokens, model.eos,
                                         session.layers[i].ple, src);
                }
            }
        }
    }
    Array positions(position_ids, {rows, 3}, mx::int32);
    const bool fused_decode_moe = decoding && rows == 1 && !model.dense_27b &&
        mx::default_device() == mx::Device::gpu && [] {
            const auto* value = std::getenv("VESPERFORGE_FLASH_DECODE_MOE");
            return !value || std::string_view(value) == "1";
        }();
    const bool flash_prefill = !model.dense_27b && rows > 1;
    const auto* pair_flag = flash_prefill ? std::getenv("VESPERFORGE_FLASH_PREFILL_PAIR") : nullptr;
    const bool pair_layers = flash_prefill && (pair_flag
        ? std::string_view(pair_flag) == "1"
        : x.dtype() == mx::bfloat16 && mx::default_device() == mx::Device::gpu);
    const bool hc_bulk = flash_prefill && !decoding && vision.empty() &&
                         rows >= 64 && x.dtype() == mx::bfloat16 &&
                         flash_hc_bulk::available(model.scoped_batch_defaults, model.width());
    const bool hc_v2 = decoding && !model.dense_27b && rows == 1 &&
                       flash_hc_v2::enabled(model.scoped_batch_defaults);
    const bool hc_cross = hc_v2 && flash_hc_v2::cross_write_enabled(model.scoped_batch_defaults);
    std::optional<std::pair<Array, Array>> hc_residual;
    const auto flush_hc = [&] {
        if (hc_residual) {
            x = hc_write(x, hc_residual->first, hc_residual->second);
            hc_residual.reset();
            ++hc_cross_flushes;
        }
    };
    bool deferred = false;
    std::optional<flash_prefill_pipeline::Pipeline> prefill_pipeline;
    if (group_prefill && flash_prefill && rows <= flash_prefill_pipeline::max_chunk_rows &&
        !decoding && vision.empty() && x.dtype() == mx::bfloat16 &&
        flash_prefill_pipeline::enabled()) {
        prefill_pipeline.emplace();
    }
    std::optional<qwen35::DecodeEvaluation> qwen_eval;
    const bool qwen_decode = decoding && rows == 1 && token_id;
    const bool qwen_prefill = !decoding && rows > 1;
    const bool measure_seed = model.dense_27b && !decoding && token_id;
    auto phase = measure_seed ? PrefillClock::now() : PrefillClock::time_point{};
    if (model.dense_27b && (qwen_decode || qwen_prefill) && vision.empty() &&
        x.dtype() == mx::bfloat16 && mx::default_device() == mx::Device::gpu) {
        const auto* setting = qwen_decode ? std::getenv("VESPERFORGE_QWEN27_DECODE_EVAL_GROUP") : nullptr;
        const int group = qwen_decode
            ? qwen35::decode_eval_group(setting ? setting : "8", model.layers.size())
            : qwen_prefill_eval_group(model.layers.size(), "8");
        if (group != 0) {
            const auto* fence_setting = qwen_prefill ? std::getenv("VESPERFORGE_QWEN27_PREFILL_FENCE") : nullptr;
            const bool fence_previous = qwen_prefill && (!fence_setting || std::string_view(fence_setting) != "0");
            qwen_eval.emplace(group, model.layers.size(), 1, fence_previous);
        }
    }
    const bool flash_decode = decoding && !model.dense_27b && rows == 1 && token_id &&
                              vision.empty() && mx::default_device() == mx::Device::gpu;
    const int layers = static_cast<int>(model.layers.size());
    const auto* setting = flash_decode ? std::getenv("VESPERFORGE_FLASH_DECODE_EVAL_LAYERS") : nullptr;
    const int default_group = flash_decode && x.dtype() == mx::bfloat16 ? layers : 1;
    const int group = setting ? flash_decode_eval::group_size(setting, layers) : default_group;
    const auto* eager_setting = flash_decode ? std::getenv("VESPERFORGE_FLASH_DECODE_ASYNC") : nullptr;
    const bool eager_decode = flash_decode && group == layers && x.dtype() == mx::bfloat16 &&
        (!eager_setting || std::string_view(eager_setting) == "1");
    const int eager_stride = eager_decode ? flash_decode_eval::eager_stride_from_env(rows) : 0;

    std::optional<flash_decode_eval::Pending> pending;
    if (flash_decode) {
        ++flash_decode_eval::counts.steps;
        if (group > 1) {
            const auto* verify = std::getenv("VESPERFORGE_FLASH_DECODE_EVAL_VERIFY");
            pending.emplace(group, verify && std::string_view(verify) == "1");
        }
    }
    const auto fold_flash_head = [&](bool bulk = false) {
        if (model.dense_27b || !session.flash_mtp || !session.flash_mtp->valid || session.fold_suppressed) {
            return;
        }
        if (!vision.empty()) {
            session.leave_mtp();
            return;
        }
        auto hidden = hc_residual ? hc_write(x, hc_residual->first, hc_residual->second) : x;
        const FlashFold fold{&session, hidden, tokens, position_ids[3 * (rows - 1)], decoding};
        flash_mtp_observe(model, {&fold, 1}, bulk);
    };
    const bool capture_dflash = !model.dense_27b && !model.glm &&
        session.flash_dflash2 && session.flash_dflash2->valid && !session.fold_suppressed;
    if (capture_dflash && !vision.empty()) {
        session.flash_dflash2->invalidate();
    }
    const std::optional<int> dflash_total_prompt = (capture_dflash && vision.empty())
        ? prepare_dflash_capture_total(*session.flash_dflash2, position_ids, rows, decoding)
        : std::nullopt;
    const bool capture_qwen27_dflash = model.dense_27b &&
        session.qwen27_dflash2 && session.qwen27_dflash2->valid && !session.fold_suppressed;
    if (capture_qwen27_dflash && !vision.empty()) {
        const bool was_valid = session.qwen27_dflash2->valid;
        session.qwen27_dflash2->invalidate();
        if (was_valid && session.history_copy) {
            session.history_copy->restart(0);
        }
    }
    const std::optional<int> qwen27_dflash_total_prompt = [&]() -> std::optional<int> {
        if (!capture_qwen27_dflash || !vision.empty()) return std::nullopt;
        const bool was_valid = session.qwen27_dflash2->valid;
        auto total = prepare_dflash_capture_total(*session.qwen27_dflash2, position_ids, rows, decoding);
        if (was_valid && !session.qwen27_dflash2->valid && session.history_copy) {
            session.history_copy->restart(0);
        }
        return total;
    }();
    struct ClearDFlashTapOnThrow {
        flash_dflash2::FlashDFlash2Session* df = nullptr;
        Qwen27DFlash2Session* q27 = nullptr;
        ~ClearDFlashTapOnThrow() {
            if (df) {
                df->tap_buffer.clear();
            }
            if (q27) {
                q27->tap_buffer.clear();
            }
        }
    } dflash_guard{dflash_total_prompt ? &*session.flash_dflash2 : nullptr,
                   qwen27_dflash_total_prompt ? &*session.qwen27_dflash2 : nullptr};
    const auto flush_dflash_taps = [&] {
        if (dflash_total_prompt && session.flash_dflash2 && session.flash_dflash2->valid) {
            auto& df = *session.flash_dflash2;
            df.tap_buffer.flush_to_state(*df.model, df.state);
            if (session.history_copy) {
                session.history_copy->append(tokens);
            }
            if (!decoding && df.expected_prompt_tokens > 0 &&
                position_ids[0] + rows >= df.expected_prompt_tokens) {
                df.expected_prompt_tokens = 0;
            }
        }
        if (qwen27_dflash_total_prompt && session.qwen27_dflash2 && session.qwen27_dflash2->valid) {
            auto& df = *session.qwen27_dflash2;
            df.tap_buffer.flush_to_state(*df.model, df.state);
            if (session.history_copy) {
                session.history_copy->append(tokens);
            }
            if (!decoding && df.expected_prompt_tokens > 0 &&
                position_ids[0] + rows >= df.expected_prompt_tokens) {
                df.expected_prompt_tokens = 0;
            }
        }
        dflash_guard.df = nullptr;
        dflash_guard.q27 = nullptr;
    };
    std::optional<Array> qwen35_pre_norm;
    for (size_t i = 0; i < model.layers.size(); ++i) {
        const auto& layer = model.layers[i];
        auto& state = session.layers[i];
        const auto& prefix = layer.prefix;
        if (model.dense_27b) {
            const Array* next_norm_w = (!decoding && x.shape(0) >= qwen35::prefill_residual_norm_min_rows &&
                                        i + 1 < model.layers.size())
                ? &weights.get(model.layers[i + 1].prefix + ".input_layernorm.weight")
                : nullptr;
            auto step_out = qwen35::block_fused(
                weights, prefix, layer.linear, x, positions, state.dense, model.rotary,
                qwen35_pre_norm ? &*qwen35_pre_norm : nullptr, next_norm_w);
            x = std::move(step_out.hidden);
            qwen35_pre_norm = std::move(step_out.next_norm);
            if (qwen27_dflash_total_prompt && session.qwen27_dflash2 && session.qwen27_dflash2->valid) {
                const bool eager_tap = !decoding && !qwen_eval;
                if (const Array* tail = session.qwen27_dflash2->tap_buffer.observe(
                        static_cast<int>(i), x, position_ids[0], *qwen27_dflash_total_prompt, eager_tap)) {
                    if (qwen_eval) {
                        qwen_eval->keep(*tail);
                    }
                }
            }
            if (qwen_eval) {
                if (qwen35_pre_norm) {
                    qwen_eval->keep(*qwen35_pre_norm);
                }
                qwen_eval->keep(state.dense);
                const auto submitted = qwen_eval->submit(i + 1, x);
                if (!qwen_decode) {
                    qwen27_prefill_async_submissions += submitted;
                }
                continue;
            }
        } else {
            if (layer.has_ple) {
                flush_hc();
                x = ple(weights, prefix, x, tokens, model.eos, state.ple, model.ple_source(i), decoding, true);
                if (!decoding && ple_detail::early_prefetch_enabled() &&
                    !g_ple_prefill_lookahead.empty()) {
                    const auto next = g_ple_prefill_lookahead[0];
                    if (next.size() > 16 &&
                        next.size() <= ple_detail::max_chunk_prefetch_tokens) {
                        if (const auto& src = model.ple_source(i); src && src.prefetch) {
                            ple_detail::prefetch_chunk(weights, prefix, next, model.eos, state.ple,
                                                       src);
                        }
                    }
                }
            }
            const auto attention_prefix = prefix + ".attn_hyper_connection";
            const auto mlp_prefix = prefix + ".mlp_hyper_connection";
            auto* taps = dflash_total_prompt && session.flash_dflash2 && session.flash_dflash2->valid
                ? &session.flash_dflash2->tap_buffer : nullptr;
            const auto capture_tap = [&](dflash2::TapAdapter source, const Array& input) {
                if (!taps) return;
                const bool eager_tap = !decoding && !prefill_pipeline;
                if (const Array* tail = taps->observe(static_cast<int>(i), source, input,
                                                     position_ids[0], *dflash_total_prompt, eager_tap)) {
#ifdef VESPERFORGE_TEST_FLASH_HC_TAPS
                    trace_flash_hc_feature(session, static_cast<int>(i),
                        std::max(position_ids[0], *dflash_total_prompt - taps->sliding_window), source, *tail);
#endif
                    if (prefill_pipeline) {
                        prefill_pipeline->keep(*tail);
                    }
                    if (pending) {
                        pending->keep(*tail);
                    }
                }
            };
            const auto attn_branch = [&](const Array& mixed) {
#ifdef VESPERFORGE_TEST_FLASH_HC_TAPS
                trace_flash_hc_tap(session, static_cast<int>(i), position_ids[0],
                                   dflash2::TapAdapter::NextLayerHcAttnMixed, mixed);
#endif
                capture_tap(dflash2::TapAdapter::NextLayerHcAttnMixed, mixed);
                return attention(weights, prefix, layer.linear, mixed, positions, state.attention, model.rotary, decoding && rows == 1);
            };
            const auto mlp_branch = [&](const Array& mixed) {
                return moe(model, prefix + ".mlp", mixed,
                           fused_decode_moe ? &state.decode_moe : nullptr);
            };
            auto fused_attn = [&]() -> std::optional<flash_hc_v2::Result> {
                if (!hc_v2 || hc_bulk) {
                    return std::nullopt;
                }
                if (hc_residual) {
                    const flash_hc_v2::ResidualWrite write{hc_residual->first, hc_residual->second};
                    return flash_hc_v2::project(weights, attention_prefix, x, true, &write);
                }
                return flash_hc_v2::project(weights, attention_prefix, x, true);
            }();
            if (hc_bulk) {
                const bool group_end = !prefill_pipeline ||
                                       (i + 1) % flash_prefill_pipeline::layers_per_group() == 0 ||
                                       i + 1 == model.layers.size() ||
                                       model.layers[i + 1].has_ple;
                x = hc_bulk_prefill_layer(weights, attention_prefix, mlp_prefix, std::move(x),
                                          attn_branch, mlp_branch,
                                          &hc_residual, true, !group_end);
            } else if (fused_attn) {
                if (hc_residual) {
                    x = fused_attn->residual;
                    hc_residual.reset();
                    ++hc_cross_writes;
                }
                auto branch = attn_branch(fused_attn->mixed);
                const flash_hc_v2::ResidualWrite write{branch, fused_attn->injection};
                auto fused_mlp = flash_hc_v2::project(weights, mlp_prefix, x, true, &write);
                if (fused_mlp) {
                    auto mlp_output = mlp_branch(fused_mlp->mixed);
                    if (hc_cross) {
                        x = fused_mlp->residual;
                        hc_residual.emplace(std::move(mlp_output), fused_mlp->injection);
                    } else {
                        x = hc_write(fused_mlp->residual, mlp_output, fused_mlp->injection);
                    }
                } else {
                    x = hc_block(weights, mlp_prefix, hc_write(x, branch, fused_attn->injection), mlp_branch);
                }
            } else {
                flush_hc();
                x = hc_block(weights, attention_prefix, x, attn_branch);
                x = hc_block(weights, mlp_prefix, x, mlp_branch);
            }
#ifdef VESPERFORGE_TEST_FLASH_HC_TAPS
            trace_flash_hc_tap(session, static_cast<int>(i), position_ids[0],
                               dflash2::TapAdapter::PostLayerHcMean4, x, hc_residual);
#endif
            if (taps && taps->slot_for(static_cast<int>(i), dflash2::TapAdapter::PostLayerHcMean4)) {
                // Include the completed MLP residual without consuming the trunk's pending write.
                auto completed = hc_residual ? hc_write(x, hc_residual->first, hc_residual->second) : x;
                capture_tap(dflash2::TapAdapter::PostLayerHcMean4, completed);
            }
        }
        if (pending) {
            // Index tails can be independent until their block closes.
            keep_cache_roots(*pending, state);
            if (flash_decode_eval::boundary(static_cast<int>(i + 1), layers, group)) {
                if (hc_residual) {
                    pending->eval(x, hc_residual->first, hc_residual->second);
                } else {
                    pending->eval(x);
                }
                ++flash_decode_eval::counts.layer_barriers;
            }
            if (eager_decode && flash_decode_eval::eager_boundary(static_cast<int>(i), layers, eager_stride)) {
                // The token readout still waits for the cache roots kept by Pending.
                if (hc_residual) {
                    vf::async_eval(x, hc_residual->first, hc_residual->second);
                } else {
                    vf::async_eval(x);
                }
            }
            continue;
        }
        if (flash_decode) {
            ++flash_decode_eval::counts.layer_barriers;
        }
        if (prefill_pipeline) {
            keep_cache_roots(*prefill_pipeline, state);
            const bool last = i + 1 == model.layers.size();
            if (last || (i + 1) % flash_prefill_pipeline::layers_per_group() == 0) {
                flash_prefill_layer_evals += prefill_pipeline->submit(x);
                if (last) {
                    fold_flash_head(hc_bulk);
                    // Prefill callbacks and the next chunk observe materialized caches.
                    flash_prefill_layer_evals += prefill_pipeline->fence();
                    flush_dflash_taps();
                }
            }
            continue;
        }
        // Pair adjacent linear layers. Full attention uses its own barrier to bound KV scratch.
        if (pair_layers && !deferred && layer.linear && i + 1 < model.layers.size() &&
            model.layers[i + 1].linear) {
            deferred = true;
            continue;
        }
        if (deferred) {
            // Materialize cache outputs that are not dependencies of the last hidden state.
            std::vector<Array> ready;
            ready.reserve(7);
            ready.push_back(x);
            for (const auto* cache : {&session.layers[i - 1], &state}) {
                for (const auto* entry : {&cache->attention.conv_tail, &cache->attention.recurrent,
                                          &cache->ple.conv_tail}) {
                    if (*entry) {
                        ready.push_back(**entry);
                    }
                }
            }
            mx::eval(std::move(ready));
            deferred = false;
        } else if (hc_residual) {
            mx::eval(x, hc_residual->first, hc_residual->second);
        } else {
            mx::eval(x);
        }
        if (flash_prefill) {
            ++flash_prefill_layer_evals;
        }
    }
    if (model.dense_27b && session.mtp) {
        if (vision.empty()) {
            auto head_input = session.mtp->options.pre_norm_hidden
                ? x : qwen35::norm(weights, x, qwen35::norm_name);
            qwen27_mtp::observe(weights, qwen27_mtp::qwen27, model.rotary, *session.mtp,
                                head_input, Array(tokens.data(), {rows}, mx::uint32),
                                positions, position_ids[3 * (rows - 1)]);
            if (rows > 1) {
                session.mtp->shortlist.prefill(tokens, position_ids[0]);
            } else {
                session.mtp->shortlist.commit(tokens, position_ids[0]);
            }
        } else {
            session.leave_mtp();
        }
    }
    if (!token_id) {
        if (qwen_eval) {
            qwen_eval->finish(x);
        }
        if (!prefill_pipeline) {
            fold_flash_head();
            flush_dflash_taps();
        }
        return;
    }
    if (measure_seed) {
        ++qwen27_prefill_phases[0];
        qwen27_prefill_phases[1] += elapsed_ns(phase);
        phase = PrefillClock::now();
    }
    auto last = mx::slice(x, {rows - 1, 0}, {rows, x.shape(1)});
    auto fused_readout = [&]() -> std::optional<flash_hc_v2::Result> {
        if (!hc_v2) {
            return std::nullopt;
        }
        if (!hc_residual) {
            return flash_hc_v2::project(weights, mixer_name, last, false);
        }
        const flash_hc_v2::ResidualWrite write{hc_residual->first, hc_residual->second};
        auto output = flash_hc_v2::project(weights, mixer_name, last, false, &write);
        if (output) {
            ++hc_cross_writes;
        } else {
            flush_hc();
            last = x;
        }
        return output;
    }();
    auto output = model.dense_27b
        ? qwen35::norm(weights, last, qwen35::norm_name)
        : fused_readout ? fused_readout->mixed
        : hc_mix(weights, mixer_name, hc_norm(last, weights.get(std::string(mixer_name) + ".hc_norm.weight")));
    auto scores = weights.linear(output, head_name);
    if (scores.size() != vocab_size) {
        throw std::runtime_error("checkpoint output has an invalid vocabulary size");
    }
    if (flash_decode) {
        ++flash_decode_eval::counts.readout_barriers;
    }
    if (pending) {
        *token_id = read_scores(scores, logits, [&](const auto&... outputs) {
            pending->eval(outputs...);
        });
        if (!prefill_pipeline) {
            fold_flash_head();
            flush_dflash_taps();
        }
        return;
    }
    if (qwen_eval) {
        *token_id = read_scores(scores, logits, [&](const auto&... outputs) {
            qwen_eval->finish(outputs...);
        });
    } else {
        *token_id = read_scores(scores, logits);
    }
    if (measure_seed) {
        qwen27_prefill_phases[2] += elapsed_ns(phase);
    }
    if (!prefill_pipeline) {
        fold_flash_head();
        flush_dflash_taps();
    }
}

struct DecodeLane {
    Session* session;
    uint32_t token;
    int32_t position;
};

struct CopyBatchLane {
    Session* session;
    uint32_t token;
    int32_t max_emit;
};

struct SampledCopyBatchLane {
    Session* session;
    uint32_t token;
    int32_t max_emit;
    sampling::Params sample;
};

static_assert(sizeof(bool) == 1);
static_assert(sizeof(CopyBatchLane) == 16 && alignof(CopyBatchLane) == 8);
static_assert(offsetof(CopyBatchLane, session) == 0 && offsetof(CopyBatchLane, token) == 8 &&
              offsetof(CopyBatchLane, max_emit) == 12);
static_assert(sizeof(SampledCopyBatchLane) == 56 && alignof(SampledCopyBatchLane) == 8);
static_assert(offsetof(SampledCopyBatchLane, session) == 0 &&
              offsetof(SampledCopyBatchLane, token) == 8 &&
              offsetof(SampledCopyBatchLane, max_emit) == 12 &&
              offsetof(SampledCopyBatchLane, sample) == 16);
static_assert(sizeof(dsv41::CopyBatchStep) == 80 && alignof(dsv41::CopyBatchStep) == 4);
static_assert(offsetof(dsv41::CopyBatchStep, emitted) == 0 && offsetof(dsv41::CopyBatchStep, count) == 64 &&
              offsetof(dsv41::CopyBatchStep, drafted) == 68 && offsetof(dsv41::CopyBatchStep, accepted) == 72 &&
              offsetof(dsv41::CopyBatchStep, nonfinite) == 76);

inline constexpr size_t MAX_WIDE_DECODE_LANES = 8;

size_t model_decode_width(const Model* model) {
    if (!model) return 0;
    if (model->deepseek) return dsv41::MAX_DECODE_LANES;
    if (model->bailing || model->inkling2 || model->ernie55) return 4;
    return MAX_WIDE_DECODE_LANES;
}

struct BatchCounts {
    std::array<uint64_t, 5> ticks_by_width{};
    std::array<uint64_t, 5> shared_layers_by_width{};
    std::array<uint64_t, 5> fused_moe_layers_by_width{};
    std::array<uint64_t, 5> shared_gdn_by_width{};
    std::array<uint64_t, 5> shared_full_by_width{};
    std::array<uint64_t, 5> shared_ple_by_width{};
    std::array<uint64_t, 5> wide_attention_layers_by_width{};
};

thread_local BatchCounts flash_batch_counts;

struct BatchSampling {
    const sampling::Params* params;
    const uint32_t* const* masks;
    const size_t* mask_words;
    const uint32_t* const* seen;
    const size_t* seen_words;
    uint8_t* ok;
};

template<class Eval>
void read_batch_scores(const Array& scores, std::span<uint32_t> next,
                       std::span<float> margins, Eval&& eval, int vocab = vocabulary,
                       const char* family = "batch", const BatchSampling* sample = nullptr) {
    if (sample) {
        if (scores.shape() != mx::Shape{static_cast<int>(next.size()), vocab}) {
            throw std::runtime_error(std::string("invalid ") + family + " logits shape");
        }
        const auto& context = precision::current();
        if (context.scores) {
            *context.scores = scores;
        }
        const size_t words = (static_cast<size_t>(vocab) + 31) / 32;
        std::vector<uint32_t> masks;
        std::vector<uint32_t> seen;
        for (size_t i = 0; i < next.size(); ++i) {
            if (sample->params[i].flags & sampling::flag_mask) {
                if (!sample->masks || !sample->mask_words || !sample->masks[i] || sample->mask_words[i] != words) {
                    throw std::invalid_argument("invalid batch sampling mask length");
                }
                masks.resize(next.size() * words);
                std::copy_n(sample->masks[i], words, masks.data() + i * words);
            }
            if (sample->params[i].flags & sampling::flag_seen) {
                if (!sample->seen || !sample->seen_words || !sample->seen[i] || sample->seen_words[i] != words) {
                    throw std::invalid_argument("invalid batch sampling seen bitmap length");
                }
                seen.resize(next.size() * words);
                std::copy_n(sample->seen[i], words, seen.data() + i * words);
            }
        }
        auto result = sampling::sample_readout(scores, {sample->params, next.size()}, masks, seen);
        eval(result);
        const auto* rows = result.data<uint32_t>();
        for (size_t i = 0; i < next.size(); ++i) {
            sample->ok[i] = rows[2 * i] != 0;
            next[i] = rows[2 * i + 1];
        }
        return;
    }
    read_batch_text_scores(scores, next, margins, std::forward<Eval>(eval), vocab, family);
}

struct CohortView {
    Session& session;
    std::span<const uint32_t> tokens;
    const int32_t* position_ids;
    Array positions;
    int offset;
    int rows;
    bool emit_seed;

    Array slice(const Array& x) const {
        return mx::slice(x, {offset, 0}, {offset + rows, x.shape(1)});
    }
};

Array prefill_dense_cohort(const Model& model, Array x, std::span<const CohortView> views) {
    if (views.size() > 1 && views.front().emit_seed) {
        std::vector<Array> parts;
        parts.reserve(views.size());
        for (const auto& view : views) {
            const CohortView single{view.session, view.tokens, view.position_ids, view.positions,
                                    0, view.rows, view.emit_seed};
            parts.push_back(prefill_dense_cohort(model, view.slice(x), {&single, 1}));
        }
        return mx::concatenate(std::move(parts), 0);
    }
    const auto layers = model.layers.size();
    const int group = qwen_prefill_eval_group(layers, "8");
    const auto* fence_setting = std::getenv("VESPERFORGE_QWEN27_PREFILL_FENCE");
    const bool fence_previous = !fence_setting || std::string_view(fence_setting) != "0";
    qwen35::DecodeEvaluation pending(group == 0 ? 1 : group, layers, views.size(), fence_previous);
    std::vector<std::optional<int>> qwen27_dflash_totals(views.size());
    for (size_t v = 0; v < views.size(); ++v) {
        auto& s = views[v].session;
        if (s.qwen27_dflash2 && s.qwen27_dflash2->valid && !s.fold_suppressed) {
            qwen27_dflash_totals[v] = prepare_dflash_capture_total(
                *s.qwen27_dflash2, views[v].position_ids, views[v].rows, false);
            if (!s.qwen27_dflash2->valid && s.history_copy) {
                s.history_copy->restart(0);
            }
        }
    }
    struct ClearDenseCohortDFlashTaps {
        std::span<const CohortView> views;
        std::vector<std::optional<int>>& totals;
        bool active = true;
        ~ClearDenseCohortDFlashTaps() {
            if (!active) return;
            for (size_t v = 0; v < views.size(); ++v) {
                if (totals[v] && views[v].session.qwen27_dflash2) {
                    views[v].session.qwen27_dflash2->tap_buffer.clear();
                }
            }
        }
    } cohort_qwen27_guard{views, qwen27_dflash_totals};
    std::vector<qwen35::PrefillAttentionLane> lanes;
    lanes.reserve(views.size());
    std::optional<Array> cohort_pre_norm;
    for (size_t i = 0; i < layers; ++i) {
        const auto& layer = model.layers[i];
        lanes.clear();
        for (const auto& view : views) {
            lanes.push_back({&view.session.layers[i].dense, view.positions});
        }
        const Array* next_norm_w = (x.shape(0) >= qwen35::prefill_residual_norm_min_rows &&
                                    i + 1 < layers)
            ? &model.weights.get(model.layers[i + 1].prefix + ".input_layernorm.weight")
            : nullptr;
        auto step_out = qwen35::block_with_attention_fused(
            model.weights, layer.prefix, x,
            [&](const Array& input) {
                return qwen35::prefill_attention(model.weights, layer.prefix, layer.linear, input,
                                                 lanes, model.rotary);
            },
            cohort_pre_norm ? &*cohort_pre_norm : nullptr, next_norm_w);
        x = std::move(step_out.hidden);
        cohort_pre_norm = std::move(step_out.next_norm);
        if (cohort_pre_norm) {
            pending.keep(*cohort_pre_norm);
        }
        for (size_t v = 0; v < views.size(); ++v) {
            if (qwen27_dflash_totals[v] && views[v].session.qwen27_dflash2 &&
                views[v].session.qwen27_dflash2->valid) {
                auto& df = *views[v].session.qwen27_dflash2;
                if (df.tap_buffer.layer_to_slot.contains(static_cast<int>(i))) {
                    if (const Array* tail = df.tap_buffer.observe(
                            static_cast<int>(i), views[v].slice(x),
                            views[v].position_ids[0], *qwen27_dflash_totals[v], false)) {
                        pending.keep(*tail);
                    }
                }
            }
        }
        for (const auto& lane : lanes) {
            pending.keep(*lane.cache);
        }
        if (group == 0) {
            pending.finish(x);
        } else {
            qwen27_prefill_async_submissions += pending.submit(i + 1, x);
        }
    }
    pending.finish(x);
    for (size_t v = 0; v < views.size(); ++v) {
        if (qwen27_dflash_totals[v] && views[v].session.qwen27_dflash2 &&
            views[v].session.qwen27_dflash2->valid) {
            auto& df = *views[v].session.qwen27_dflash2;
            df.tap_buffer.flush_to_state(*df.model, df.state);
            if (views[v].session.history_copy) {
                views[v].session.history_copy->append(views[v].tokens);
            }
            if (df.expected_prompt_tokens > 0 &&
                views[v].position_ids[0] + views[v].rows >= df.expected_prompt_tokens) {
                df.expected_prompt_tokens = 0;
            }
        }
    }
    cohort_qwen27_guard.active = false;
    for (const auto& view : views) {
        if (auto& mtp = view.session.mtp) {
            auto hidden = view.slice(x);
            if (!mtp->options.pre_norm_hidden) {
                hidden = qwen35::norm(model.weights, hidden, qwen35::norm_name);
            }
            qwen27_mtp::observe(model.weights, qwen27_mtp::qwen27, model.rotary, *mtp, hidden,
                                Array(view.tokens.data(), {view.rows}, mx::uint32), view.positions,
                                view.position_ids[3 * (view.rows - 1)]);
            mtp->shortlist.prefill(view.tokens, view.position_ids[0]);
        }
    }
    return x;
}

Array flash_cohort_attention(const Model& model, const Layer& layer, size_t index,
                             const Array& mixed, std::span<const CohortView> views) {
    const auto& weights = model.weights;
    const auto name = layer.prefix + (layer.linear ? ".linear_attn" : ".self_attn");
    std::vector<Array> states;
    states.reserve(views.size());
    if (layer.linear) {
        const auto projected = attention_detail::delta_inputs(weights, name, mixed);
        const auto& norm_w = weights.get(name + ".norm.weight");
        const int value_heads = projected.z.shape(1) / attention_detail::gdn_head_dim;
        constexpr int gdn_tile_rows = 4096;
        bool can_batch_gdn = views.size() >= 2 &&
            views.size() <= static_cast<size_t>(gdn_out_norm::max_lanes) &&
            gdn_out_norm::lanes_enabled() &&
            mx::default_device() == mx::Device::gpu &&
            projected.qkv.dtype() == mx::bfloat16 && projected.z.dtype() == mx::bfloat16 &&
            (norm_w.dtype() == mx::bfloat16 || norm_w.dtype() == mx::float32) &&
            norm_w.shape() == mx::Shape{attention_detail::gdn_head_dim} &&
            value_heads > 0 &&
            gdn_out_norm::lanes_qualified(false, projected.z.dtype(), norm_w.dtype());
        int expected_offset = 0;
        if (can_batch_gdn) {
            for (const auto& view : views) {
                if (view.rows < 1 || view.rows > gdn_tile_rows || view.offset != expected_offset) {
                    can_batch_gdn = false;
                    break;
                }
                expected_offset += view.rows;
            }
            if (expected_offset != projected.qkv.shape(0)) {
                can_batch_gdn = false;
            }
        }
        if (can_batch_gdn) {
            const auto& dt_bias = weights.get(name + ".dt_bias");
            const auto& rate_log = weights.get(name + ".A_log");
            const bool decay_beta_ok = attention_detail::gdn_decay_beta_enabled() &&
                projected.a.dtype() == mx::bfloat16 && projected.b.dtype() == mx::bfloat16 &&
                (dt_bias.dtype() == mx::bfloat16 || dt_bias.dtype() == mx::float32) &&
                (rate_log.dtype() == mx::bfloat16 || rate_log.dtype() == mx::float32) &&
                projected.a.ndim() == 2 && projected.b.shape() == projected.a.shape() &&
                dt_bias.shape() == mx::Shape{value_heads} && rate_log.shape() == mx::Shape{value_heads} &&
                value_heads > 0 && value_heads <= 1024 &&
                attention_detail::gdn_decay_beta_qualified(rate_log.dtype(), dt_bias.dtype());
            auto decay_beta_all = decay_beta_ok
                ? attention_detail::gdn_decay_beta_fused(projected.a, projected.b, dt_bias, rate_log)
                : attention_detail::gdn_decay_beta_stock(projected.a, projected.b, dt_bias, rate_log);
            std::vector<Array> y_lanes;
            y_lanes.reserve(views.size());
            std::vector<Array> own_tails;
            for (const auto& view : views) {
                auto& state = view.session.layers[index].attention;
                const std::pair<Array, Array> lane_db{
                    mx::slice(decay_beta_all[0], {0, view.offset, 0}, {1, view.offset + view.rows, value_heads}),
                    mx::slice(decay_beta_all[1], {0, view.offset, 0}, {1, view.offset + view.rows, value_heads})};
                auto scan = attention_detail::delta_state_scan(
                    weights, name, projected.segment(view.offset, view.rows), state,
                    attention_detail::DeltaVariant::FlashNext, &lane_db);
                y_lanes.push_back(std::move(scan.y));
                if (scan.own_tail) {
                    own_tails.push_back(std::move(*scan.own_tail));
                }
            }
            auto flat = gdn_out_norm::run_lanes(y_lanes, projected.z, norm_w, attention_detail::eps, false);
            if (!own_tails.empty()) {
                flat = mx::depends({flat}, own_tails)[0];
            }
            return weights.linear(flat, name + ".out_proj");
        }
        for (const auto& view : views) {
            auto& state = view.session.layers[index].attention;
            states.push_back(attention_detail::delta_state(
                weights, name, projected.segment(view.offset, view.rows), state,
                attention_detail::DeltaVariant::FlashNext, gdn::decode_enabled()));
        }
    } else {
        const auto projected = attention_detail::full_inputs(weights, name, mixed);
        const int q_heads = attention_detail::query_heads_of(projected.q);
        bool can_batch_qsa = views.size() >= 2 &&
            views.size() <= static_cast<size_t>(attention_detail::qsa_out_gate_max_lanes) &&
            attention_detail::qsa_out_gate_enabled() &&
            projected.q.dtype() == mx::bfloat16 &&
            attention_detail::qsa_out_gate_lanes_qualified(q_heads);
        int expected_offset = 0;
        if (can_batch_qsa) {
            for (const auto& view : views) {
                if (view.rows < 1 || view.offset != expected_offset) {
                    can_batch_qsa = false;
                    break;
                }
                expected_offset += view.rows;
            }
            if (expected_offset != projected.q.shape(0)) {
                can_batch_qsa = false;
            }
        }
        if (can_batch_qsa) {
            const auto& q_norm_w = weights.get(name + ".q_norm.weight");
            const auto& k_norm_w = weights.get(name + ".k_norm.weight");
            bool can_hoist_q_rope = attention_detail::centered_norm_rope_enabled() &&
                projected.k.dtype() == mx::bfloat16 &&
                q_norm_w.ndim() == 1 && q_norm_w.flags().row_contiguous &&
                q_norm_w.shape(0) == attention_detail::full_head_dim &&
                k_norm_w.ndim() == 1 && k_norm_w.flags().row_contiguous &&
                k_norm_w.shape(0) == attention_detail::full_head_dim &&
                attention_detail::centered_norm_rope_qualified(
                    attention_detail::full_head_dim, q_norm_w.dtype(), model.rotary.yarn) &&
                attention_detail::centered_norm_rope_qualified(
                    attention_detail::full_head_dim, k_norm_w.dtype(), model.rotary.yarn);
            if (can_hoist_q_rope) {
                for (const auto& view : views) {
                    if (view.positions.ndim() != 2 || view.positions.shape(0) != view.rows ||
                        view.positions.shape(1) != 3) {
                        can_hoist_q_rope = false;
                        break;
                    }
                }
            }
            std::optional<std::pair<Array, Array>> all_trig;
            std::optional<Array> q_all_rot;
            if (can_hoist_q_rope) {
                std::vector<Array> pos_parts;
                pos_parts.reserve(views.size());
                for (const auto& view : views) {
                    pos_parts.push_back(view.positions);
                }
                auto all_positions = mx::concatenate(std::move(pos_parts), 0);
                all_trig.emplace(attention_detail::rope_cos_sin(all_positions, model.rotary, mx::bfloat16));
                auto q_all = mx::slice(
                    mx::reshape(projected.q, {expected_offset, q_heads, 2 * attention_detail::full_head_dim}),
                    {0, 0, 0}, {expected_offset, q_heads, attention_detail::full_head_dim});
                q_all_rot.emplace(attention_detail::centered_norm_rope_fused(
                    q_all, q_norm_w, all_trig->first, all_trig->second, false));
            }
            std::vector<Array> out_lanes;
            out_lanes.reserve(views.size());
            for (const auto& view : views) {
                auto& state = view.session.layers[index].attention;
                std::optional<Array> q_lane;
                std::optional<std::pair<Array, Array>> trig_lane;
                if (q_all_rot && all_trig) {
                    q_lane.emplace(mx::slice(
                        *q_all_rot, {view.offset, 0, 0},
                        {view.offset + view.rows, q_heads, attention_detail::full_head_dim}));
                    trig_lane.emplace(
                        mx::slice(all_trig->first, {view.offset, 0},
                                  {view.offset + view.rows, attention_detail::RotaryEmbedding::half}),
                        mx::slice(all_trig->second, {view.offset, 0},
                                  {view.offset + view.rows, attention_detail::RotaryEmbedding::half}));
                }
                out_lanes.push_back(attention_detail::full_attention_core(
                    weights, name, projected.segment(view.offset, view.rows), view.positions, state,
                    model.rotary, attention_detail::flash_kv_reuse_enabled(), false, false, 0, nullptr,
                    q_lane ? &*q_lane : nullptr, trig_lane ? &*trig_lane : nullptr));
            }
            auto flat = attention_detail::qsa_out_gate_lanes(out_lanes, projected.q, q_heads);
            return weights.linear(flat, name + ".o_proj");
        }
        for (const auto& view : views) {
            auto& state = view.session.layers[index].attention;
            states.push_back(attention_detail::full_attention_state(
                weights, name, projected.segment(view.offset, view.rows), view.positions, state,
                model.rotary, attention_detail::flash_kv_reuse_enabled()));
        }
    }
    return weights.linear(mx::concatenate(std::move(states), 0),
                          name + (layer.linear ? ".out_proj" : ".o_proj"));
}

Array prefill_flash_cohort(const Model& model, Array x, std::span<const CohortView> views) {
    const auto& weights = model.weights;
    const bool bf16 = x.dtype() == mx::bfloat16;
    const bool bulk = x.shape(0) >= 64 && bf16 &&
                      flash_hc_bulk::available(model.scoped_batch_defaults, model.width());
    const bool pipeline = bf16 && x.shape(0) <= flash_prefill_pipeline::max_chunk_rows &&
                          flash_prefill_pipeline::enabled();
    flash_prefill_pipeline::Pipeline pending;
    HcResidual bulk_carry;
    std::vector<std::optional<int>> dflash_totals(views.size());
    bool capture_completed = false;
    for (size_t v = 0; v < views.size(); ++v) {
        auto& s = views[v].session;
        if (s.flash_dflash2 && s.flash_dflash2->valid && !s.fold_suppressed) {
            dflash_totals[v] = prepare_dflash_capture_total(
                *s.flash_dflash2, views[v].position_ids, views[v].rows, false);
            capture_completed |= dflash_totals[v].has_value() &&
                s.flash_dflash2->tap_buffer.adapter == dflash2::TapAdapter::PostLayerHcMean4;
        }
    }
    struct ClearCohortDFlashTaps {
        std::span<const CohortView> views;
        std::vector<std::optional<int>>& totals;
        bool active = true;
        ~ClearCohortDFlashTaps() {
            if (!active) return;
            for (size_t v = 0; v < views.size(); ++v) {
                if (totals[v] && views[v].session.flash_dflash2) {
                    views[v].session.flash_dflash2->tap_buffer.clear();
                }
            }
        }
    } cohort_dflash_guard{views, dflash_totals};
    for (size_t i = 0; i < model.layers.size(); ++i) {
        const auto& layer = model.layers[i];
        if (layer.has_ple) {
            flush_hc_residual(x, bulk_carry);
            std::optional<Array> cohort_x;
            if (views.size() >= 2 && views.size() <= ple_detail::max_batch_lanes &&
                ple_detail::cohort_prefill_enabled()) {
                std::array<std::span<const uint32_t>, ple_detail::max_batch_lanes> lane_tokens{};
                std::array<PleCache*, ple_detail::max_batch_lanes> lane_caches{};
                bool contiguous_views = true;
                int expected_offset = 0;
                for (size_t v = 0; v < views.size(); ++v) {
                    if (views[v].offset != expected_offset || views[v].rows <= 0 ||
                        static_cast<size_t>(views[v].rows) != views[v].tokens.size()) {
                        contiguous_views = false;
                        break;
                    }
                    expected_offset += views[v].rows;
                    lane_tokens[v] = views[v].tokens;
                    lane_caches[v] = &views[v].session.layers[i].ple;
                }
                if (contiguous_views && expected_offset == x.shape(0)) {
                    cohort_x = ple_cohort(
                        weights, layer.prefix, x,
                        std::span<const std::span<const uint32_t>>(lane_tokens.data(), views.size()),
                        model.eos,
                        std::span<PleCache* const>(lane_caches.data(), views.size()),
                        model.ple_source(i), true);
                }
            }
            if (cohort_x) {
                x = std::move(*cohort_x);
            } else {
                std::vector<Array> additions;
                additions.reserve(views.size());
                for (const auto& view : views) {
                    additions.push_back(ple(weights, layer.prefix, view.slice(x), view.tokens, model.eos,
                                            view.session.layers[i].ple, model.ple_source(i), false));
                }
                x = x + mx::concatenate(std::move(additions), 0);
            }
            if (ple_detail::early_prefetch_enabled() && !g_ple_prefill_lookahead.empty()) {
                if (const auto& src = model.ple_source(i); src && src.prefetch) {
                    const size_t n = std::min(views.size(), g_ple_prefill_lookahead.size());
                    for (size_t v = 0; v < n; ++v) {
                        const auto next = g_ple_prefill_lookahead[v];
                        if (next.size() > 16 &&
                            next.size() <= ple_detail::max_chunk_prefetch_tokens) {
                            ple_detail::prefetch_chunk(weights, layer.prefix, next, model.eos,
                                                       views[v].session.layers[i].ple, src);
                        }
                    }
                }
            }
        }
        const auto capture_taps = [&](dflash2::TapAdapter source, const Array& input,
                                      const HcResidual* carry = nullptr) {
            std::optional<Array> captured_input;
            for (size_t v = 0; v < views.size(); ++v) {
                if (dflash_totals[v] && views[v].session.flash_dflash2 &&
                    views[v].session.flash_dflash2->valid) {
                    auto& df = *views[v].session.flash_dflash2;
                    if (df.tap_buffer.slot_for(static_cast<int>(i), source)) {
                        if (!captured_input) {
                            captured_input = carry && *carry ? hc_write(input, (*carry)->first, (*carry)->second) : input;
                        }
                        if (const Array* tail = df.tap_buffer.observe(
                                static_cast<int>(i), source, views[v].slice(*captured_input),
                                views[v].position_ids[0], *dflash_totals[v], false)) {
#ifdef VESPERFORGE_TEST_FLASH_HC_TAPS
                            trace_flash_hc_feature(views[v].session, static_cast<int>(i),
                                std::max(views[v].position_ids[0], *dflash_totals[v] - df.tap_buffer.sliding_window),
                                source, *tail);
#endif
                            if (pipeline) {
                                pending.keep(*tail);
                            }
                        }
                    }
                }
            }
        };
#ifdef VESPERFORGE_TEST_FLASH_HC_TAPS
        const auto trace_views = [&](dflash2::TapAdapter source, const Array& x, const HcResidual& carry) {
            for (const auto& view : views) {
                if (!view.session.flash_hc_tap_trace) continue;
                HcResidual lane_carry;
                if (carry) lane_carry.emplace(view.slice(carry->first), view.slice(carry->second));
                trace_flash_hc_tap(view.session, static_cast<int>(i), view.position_ids[0],
                                   source, view.slice(x), lane_carry);
            }
        };
#endif
        const auto attend = [&](const Array& mixed) {
#ifdef VESPERFORGE_TEST_FLASH_HC_TAPS
            trace_views(dflash2::TapAdapter::NextLayerHcAttnMixed, mixed, {});
#endif
            capture_taps(dflash2::TapAdapter::NextLayerHcAttnMixed, mixed);
            return flash_cohort_attention(model, layer, i, mixed, views);
        };
        const auto mlp = [&](const Array& mixed) {
            return moe(model, layer.prefix + ".mlp", mixed, nullptr);
        };
        const bool group_end = !pipeline ||
                               (i + 1) % flash_prefill_pipeline::layers_per_group() == 0 ||
                               i + 1 == model.layers.size() ||
                               model.layers[i + 1].has_ple;
        if (bulk) {
            x = hc_bulk_prefill_layer(weights, layer.prefix + ".attn_hyper_connection",
                                     layer.prefix + ".mlp_hyper_connection", std::move(x),
                                     attend, mlp, &bulk_carry, true, !group_end);
        } else {
            x = hc_layer(weights, layer.prefix, x, attend, mlp, false, false, false);
        }
#ifdef VESPERFORGE_TEST_FLASH_HC_TAPS
        trace_views(dflash2::TapAdapter::PostLayerHcMean4, x, bulk_carry);
#endif
        if (capture_completed) {
            capture_taps(dflash2::TapAdapter::PostLayerHcMean4, x, &bulk_carry);
        }
        if (pipeline) {
            for (const auto& view : views) {
                keep_cache_roots(pending, view.session.layers[i]);
            }
            if ((i + 1) % flash_prefill_pipeline::layers_per_group() == 0 || i + 1 == model.layers.size()) {
                flush_hc_residual(x, bulk_carry);
                flash_prefill_layer_evals += pending.submit(x);
            }
        } else {
            flush_hc_residual(x, bulk_carry);
            std::vector<Array> roots{x};
            for (const auto& view : views) {
                for (const auto* root : flash_cache_roots(view.session.layers[i])) {
                    if (*root) {
                        roots.push_back(**root);
                    }
                }
            }
            mx::eval(std::move(roots));
            ++flash_prefill_layer_evals;
        }
    }
    flush_hc_residual(x, bulk_carry);
    std::vector<FlashFold> folds;
    for (const auto& view : views) {
        if (view.session.flash_mtp && view.session.flash_mtp->valid) {
            folds.push_back({&view.session, view.slice(x), view.tokens,
                             view.position_ids[3 * (view.rows - 1)], false});
        }
    }
    if (!folds.empty()) {
        flash_mtp_observe(model, folds, bulk);
    }
    flash_prefill_layer_evals += pending.fence();
    for (size_t v = 0; v < views.size(); ++v) {
        if (dflash_totals[v] && views[v].session.flash_dflash2 &&
            views[v].session.flash_dflash2->valid) {
            auto& df = *views[v].session.flash_dflash2;
            df.tap_buffer.flush_to_state(*df.model, df.state);
            if (views[v].session.history_copy) {
                views[v].session.history_copy->append(views[v].tokens);
            }
            if (df.expected_prompt_tokens > 0 &&
                views[v].position_ids[0] + views[v].rows >= df.expected_prompt_tokens) {
                df.expected_prompt_tokens = 0;
            }
        }
    }
    cohort_dflash_guard.active = false;
    return x;
}

struct DeepSeekLookahead {
    const uint32_t* tokens;
    size_t rows;
};

bool segment_is_sampled(const BatchSampling* sample, size_t i) {
    return sample && sample->params &&
           (sample->params[i].temperature > 0.0f ||
            (sample->params[i].flags & sampling::flag_mask) != 0);
}

uint32_t read_cohort_seed(const Array& scores, size_t i, const BatchSampling* sample) {
    if (segment_is_sampled(sample, i)) {
        std::span<const uint32_t> mask;
        if ((sample->params[i].flags & sampling::flag_mask) != 0) {
            if (!sample->masks || !sample->mask_words || !sample->masks[i]) {
                throw std::invalid_argument("invalid cohort sampling mask");
            }
            mask = {sample->masks[i], sample->mask_words[i]};
        }
        return sampling::read_sampled(scores, sample->params[i], mask, {}, {},
                                      [](const auto&... outputs) { mx::eval(outputs...); });
    }
    return read_scores(scores, {});
}

void prefill_cohort(const Model& model, std::span<const VfCohortSegment> segments,
                    std::span<uint32_t> seeds, std::span<const DeepSeekLookahead> lookahead = {},
                    dsv41::PrefillPause* pause = nullptr,
                    const BatchSampling* sample = nullptr) {
    if (segments.empty() || segments.size() > 16) {
        throw std::invalid_argument("invalid prefill cohort size");
    }
    if (model.inkling2) {
        const auto plan = precision::current().effective();
        if ((plan & ~precision::k_inkling2_rot4_kv) != precision::exact || segments.size() > 4) {
            throw std::invalid_argument("invalid Inkling 2 prefill plan or width");
        }
        std::vector<inkling2::PrefillLane> lanes;
        std::vector<std::vector<int32_t>> tokens;
        std::vector<int> start_positions;
        tokens.reserve(segments.size());
        start_positions.reserve(segments.size());
        for (const auto& segment : segments) {
            auto* state = static_cast<Session*>(segment.session);
            if (!state || &state->model != &model || std::any_of(lanes.begin(), lanes.end(),
                [&](const auto& lane) { return lane.session == &*state->inkling2; })) {
                throw std::invalid_argument("invalid Inkling 2 prefill lane");
            }
            const std::span<const uint32_t> ids{segment.tokens, segment.rows};
            inkling2_validate(*state, ids, segment.positions, 3);
            start_positions.push_back(state->inkling2->position());
            tokens.emplace_back(ids.begin(), ids.end());
            const bool want_readout = (segment.flags & vf_cohort_emit_seed) != 0;
            lanes.push_back({&*state->inkling2, tokens.back(), 0, want_readout});
        }
        const auto logits = inkling2::forward_prefill_cohort(*model.inkling2, lanes, plan);
        for (size_t i = 0; i < segments.size(); ++i) {
            auto* state = static_cast<Session*>(segments[i].session);
            if (state->inkling2_dflash2 && state->inkling2_dflash2->valid) {
                int valid_tail = 0;
                auto ext_taps = state->inkling2->take_external_taps(&valid_tail);
                state->inkling2_dflash2->commit_taps(
                    std::move(ext_taps), start_positions[i],
                    static_cast<int>(segments[i].rows), true, valid_tail);
                if (!state->inkling2_dflash2->valid) {
                    state->inkling2->clear_external_taps();
                }
            }
            auto& copy = state->history_copy;
            if (copy) copy->append({segments[i].tokens, segments[i].rows});
        }
        for (size_t i = 0; i < seeds.size(); ++i) {
            if (segments[i].flags & vf_cohort_emit_seed) {
                seeds[i] = read_cohort_seed(mx::slice(logits, {static_cast<int>(i), 0},
                    {static_cast<int>(i + 1), model.inkling2->config.unpadded_vocab_size}), i, sample);
            }
        }
        return;
    }
    if (model.nemochonk) {
        const auto plan = precision::current().effective();
        if (plan != precision::exact || segments.size() > 4) {
            throw std::invalid_argument("invalid NemoChonk prefill plan or width");
        }
        std::vector<nemochonk::PrefillLane> lanes;
        lanes.reserve(segments.size());
        for (const auto& segment : segments) {
            auto* state = static_cast<Session*>(segment.session);
            if (!state || &state->model != &model || !state->nemochonk ||
                std::any_of(lanes.begin(), lanes.end(),
                    [&](const auto& lane) { return lane.session == &*state->nemochonk; })) {
                throw std::invalid_argument("invalid NemoChonk prefill lane");
            }
            const std::span<const uint32_t> ids{segment.tokens, segment.rows};
            nemochonk_validate(*state, ids, segment.positions, 3);
            const bool want_readout = (segment.flags & vf_cohort_emit_seed) != 0;
            lanes.push_back({&*state->nemochonk, ids, want_readout});
        }
        const auto results = nemochonk::forward_prefill_cohort(*model.nemochonk, lanes);
        for (size_t i = 0; i < seeds.size() && i < results.size(); ++i) {
            if ((segments[i].flags & vf_cohort_emit_seed) && results[i].has_value()) {
                seeds[i] = read_cohort_seed(*results[i], i, sample);
            }
        }
        return;
    }
    if (model.ernie55) {
        const auto plan = precision::current().effective();
        if ((plan & ~precision::c_ernie55_prefill) != precision::exact || segments.size() > 4) {
            throw std::invalid_argument("invalid ERNIE 5.5 prefill plan or width");
        }
        std::vector<ernie55::PrefillLane> lanes;
        std::vector<std::vector<int32_t>> tokens;
        tokens.reserve(segments.size());
        for (const auto& segment : segments) {
            auto* state = static_cast<Session*>(segment.session);
            if (!state || &state->model != &model || std::any_of(lanes.begin(), lanes.end(),
                [&](const auto& lane) { return lane.session == &*state->ernie55; })) {
                throw std::invalid_argument("invalid ERNIE 5.5 prefill lane");
            }
            const std::span<const uint32_t> ids{segment.tokens, segment.rows};
            ernie55_validate(*state, ids, segment.positions, 3);
            tokens.emplace_back(ids.begin(), ids.end());
            const bool want_readout = (segment.flags & vf_cohort_emit_seed) != 0;
            lanes.push_back({&*state->ernie55, tokens.back(), want_readout});
        }
        const auto logits = ernie55::forward_prefill_cohort(*model.ernie55, lanes,
            plan & ~precision::c_ernie55_prefill, false, !(plan & precision::c_ernie55_prefill));
        for (const auto& segment : segments) {
            auto& copy = static_cast<Session*>(segment.session)->history_copy;
            if (copy) copy->append({segment.tokens, segment.rows});
        }
        for (size_t i = 0; i < seeds.size(); ++i) {
            if (segments[i].flags & vf_cohort_emit_seed) {
                seeds[i] = read_cohort_seed(mx::slice(logits, {static_cast<int>(i), 0},
                    {static_cast<int>(i + 1), model.ernie55->config.vocab_size}), i, sample);
            }
        }
        return;
    }
    if (model.bailing) {
        const auto plan = precision::current().effective();
        if ((plan & ~precision::c_bailing_prefill) != precision::exact || segments.size() > 4) {
            throw std::invalid_argument("invalid Bailing prefill plan or width");
        }
        std::vector<bailing::PrefillLane> lanes;
        std::vector<std::vector<int32_t>> tokens;
        tokens.reserve(segments.size());
        for (const auto& segment : segments) {
            auto* state = static_cast<Session*>(segment.session);
            if (!state || &state->model != &model || std::any_of(lanes.begin(), lanes.end(),
                [&](const auto& lane) { return lane.session == &*state->bailing; })) {
                throw std::invalid_argument("invalid Bailing prefill lane");
            }
            const std::span<const uint32_t> ids{segment.tokens, segment.rows};
            bailing_validate(*state, ids, segment.positions, 3);
            tokens.emplace_back(ids.begin(), ids.end());
            const bool want_readout = (segment.flags & vf_cohort_emit_seed) != 0;
            lanes.push_back({&*state->bailing, tokens.back(), want_readout});
        }
        const auto logits = bailing::forward_prefill_cohort(*model.bailing, lanes, plan);
        for (const auto& segment : segments) {
            static_cast<Session*>(segment.session)->append_bailing_copy({segment.tokens, segment.rows});
        }
        for (size_t i = 0; i < seeds.size(); ++i) {
            if (segments[i].flags & vf_cohort_emit_seed) {
                seeds[i] = read_cohort_seed(mx::slice(logits, {static_cast<int>(i), 0},
                    {static_cast<int>(i + 1), model.bailing->config.vocab_size}), i, sample);
            }
        }
        return;
    }
    if (model.deepseek) {
        const auto plan = precision::current().effective();
        if (!deepseek_plan_supported(plan, true) || segments.size() > dsv41::MAX_PREFILL_LANES) {
            throw std::invalid_argument("DeepSeek cohorts support up to four sessions");
        }
        std::vector<dsv41::Session*> sessions;
        std::vector<dsv41::PrefillSegment> inputs;
        std::vector<DeepSeekEngramLane> lanes;
        inputs.reserve(segments.size());
        for (const auto& segment : segments) {
            auto* state = static_cast<Session*>(segment.session);
            if (!state || &state->model != &model || !segment.tokens || !segment.rows ||
                segment.rows > 8192 || (segment.flags & ~(vf_cohort_emit_seed | vf_cohort_keep_cones)) ||
                ((segment.flags & vf_cohort_emit_seed) && seeds.empty()) ||
                std::find(sessions.begin(), sessions.end(), &*state->deepseek) != sessions.end()) {
                throw std::invalid_argument("invalid DeepSeek prefill segment");
            }
            if (state->deepseek->is_multimodal()) {
                throw std::invalid_argument("DeepSeek multimodal sessions do not support cohort prefill");
            }
            const std::span tokens(segment.tokens, segment.rows);
            // A resumed trunk compares its segments with the ones validated before the pause.
            if (!pause || !pause->active()) deepseek_validate(*state, tokens, segment.positions, true);
            auto& session = *state->deepseek;
            sessions.push_back(&session);
            const bool emit = (segment.flags & vf_cohort_emit_seed) != 0;
            const bool flush = emit || session.active_turn || session.active_step;
            inputs.push_back({.tokens = {tokens.begin(), tokens.end()}, .flush_cone = flush, .emit_logits = emit,
                              .replay_others = (segment.flags & vf_cohort_keep_cones) == 0});
            inputs.back().is_image = deepseek_image_mask(model, inputs.back().tokens);
            auto lane = deepseek_lane(session, inputs.back().tokens);
            if (!lookahead.empty()) {
                lane.next_tokens = lookahead[lanes.size()].tokens;
                lane.next_rows = lookahead[lanes.size()].rows;
                if (lane.next_rows > 8192 || (lane.next_rows && !lane.next_tokens)) {
                    throw std::invalid_argument("invalid DeepSeek prefill lookahead");
                }
            }
            lanes.push_back(lane);
        }
        const auto engram = deepseek_engram(model, lanes, true,
                                            pause ? pause->next_engram_table(model.deepseek->config) : 0);
        std::vector<Array> scores;
        if (!dsv41::forward_prefill_cohort(*model.deepseek, sessions, inputs, &engram,
                                           plan, model.deepseek_cone, scores, pause)) {
            return;
        }
        for (size_t i = 0; i < segments.size(); ++i) {
            if (segments[i].flags & vf_cohort_emit_seed) {
                seeds[i] = read_cohort_seed(scores[i], i, sample);
            }
        }
        for (size_t i = 0; i < segments.size(); ++i) {
            auto* state = static_cast<Session*>(segments[i].session);
            state->deepseek_copy_window = {};
            state->deepseek_dspark_budget = {};
            state->copy_streak_active = false;
            if (state->deepseek_copy) {
                state->deepseek_copy->append({segments[i].tokens, segments[i].rows});
            }
        }
        return;
    }
    if (model.glm && segments.size() > 1 &&
        std::all_of(segments.begin(), segments.end(), [](const VfCohortSegment& seg) {
            return (seg.flags & vf_cohort_emit_seed) != 0;
        })) {
        if (seeds.size() < segments.size()) {
            throw std::invalid_argument("invalid GLM tail cohort seed buffer");
        }
        for (size_t i = 0; i < segments.size(); ++i) {
            BatchSampling one{};
            const BatchSampling* one_ptr = nullptr;
            if (sample && sample->params) {
                one.params = sample->params + i;
                one.masks = sample->masks ? sample->masks + i : nullptr;
                one.mask_words = sample->mask_words ? sample->mask_words + i : nullptr;
                one_ptr = &one;
            }
            prefill_cohort(model, segments.subspan(i, 1), seeds.subspan(i, 1), {}, nullptr, one_ptr);
        }
        return;
    }
    auto phase = PrefillClock::now();
    std::vector<CohortView> views;
    std::vector<uint32_t> tokens;
    std::vector<int32_t> last_rows;
    std::vector<size_t> seed_slots;
    views.reserve(segments.size());
    for (size_t i = 0; i < segments.size(); ++i) {
        const auto& segment = segments[i];
        auto* session = static_cast<Session*>(segment.session);
        if (!session || &session->model != &model || !segment.tokens || !segment.positions ||
            segment.rows == 0 || segment.rows > 8192 || (segment.flags & ~vf_cohort_emit_seed) ||
            ((segment.flags & vf_cohort_emit_seed) && seeds.empty())) {
            throw std::invalid_argument("invalid prefill cohort segment");
        }
        if (tokens.size() + segment.rows > 8192) {
            throw std::invalid_argument("prefill cohort exceeds 8192 rows");
        }
        const bool emit_seed = (segment.flags & vf_cohort_emit_seed) != 0;
        const int offset = static_cast<int>(tokens.size());
        const int rows = static_cast<int>(segment.rows);
        const std::span ids(segment.tokens, segment.rows);
        views.push_back({*session, ids, segment.positions, Array(segment.positions, {rows, 3}, mx::int32),
                         offset, rows, emit_seed});
        tokens.insert(tokens.end(), ids.begin(), ids.end());
        if (emit_seed) {
            last_rows.push_back(offset + rows - 1);
            seed_slots.push_back(i);
        }
    }

    std::optional<Array> output;
    std::optional<mx::config::ScopedUpdate> tf32;
    std::optional<Array> glm_embedded;
    std::vector<std::optional<Array>> glm_raw;
    if (model.glm) {
        glm_exact_fp32_scope(tf32);
        glm_embedded.emplace(glm_embedding(model, tokens));
        glm_raw.resize(views.size());
        std::vector<glm53::GlmSegmentView> glm_views;
        glm_views.reserve(views.size());
        for (size_t i = 0; i < views.size(); ++i) {
            const auto& view = views[i];
            auto& head = view.session.glm_mtp_state;
            glm_views.push_back({view.session.glm, view.rows, view.emit_seed,
                                 head && head->valid ? &glm_raw[i] : nullptr});
        }
        auto terminal = glm53::forward_cohort(model.weights, *model.glm, *glm_embedded, glm_views);
        if (terminal.size() != seed_slots.size()) {
            throw std::runtime_error("invalid GLM cohort readout");
        }
        if (!terminal.empty()) {
            output = mx::concatenate(std::move(terminal), 0);
        }
    } else {
        auto x = embedding(model.weights, tokens, {}, embedding_name, model.stream_count());
        x = model.dense_27b ? prefill_dense_cohort(model, x, views)
                            : prefill_flash_cohort(model, x, views);
        if (model.dense_27b) {
            ++qwen27_prefill_phases[3];
            qwen27_prefill_phases[5] += elapsed_ns(phase);
        }
        if (!last_rows.empty()) {
            phase = PrefillClock::now();
            const auto last = mx::take(x, Array(last_rows.data(), {static_cast<int>(last_rows.size())}, mx::int32), 0);
            output = model.dense_27b ? qwen35::norm(model.weights, last, qwen35::norm_name)
                : hc_mix(model.weights, mixer_name, hc_norm(last,
                         model.weights.get(std::string(mixer_name) + ".hc_norm.weight")));
        }
    }
    if (output) {
        auto scores = model.weights.linear(*output, model.glm ? "lm_head" : head_name, true);
        const int vocab = scores.ndim() == 2 ? scores.shape(1) : (model.glm ? glm53::vocabulary : vocabulary);
        std::vector<uint32_t> next(seed_slots.size());
        const bool any_sampled = sample && std::any_of(seed_slots.begin(), seed_slots.end(), [&](size_t slot) {
            return segment_is_sampled(sample, slot);
        });
        if (any_sampled) {
            std::vector<sampling::Params> seed_params;
            std::vector<const uint32_t*> seed_masks;
            std::vector<size_t> seed_mask_words;
            std::vector<uint8_t> seed_ok(seed_slots.size(), 0);
            seed_params.reserve(seed_slots.size());
            seed_masks.reserve(seed_slots.size());
            seed_mask_words.reserve(seed_slots.size());
            for (size_t slot : seed_slots) {
                seed_params.push_back(sample->params[slot]);
                seed_masks.push_back(sample->masks ? sample->masks[slot] : nullptr);
                seed_mask_words.push_back(sample->mask_words ? sample->mask_words[slot] : 0);
            }
            const BatchSampling seed_sample{
                seed_params.data(), seed_masks.data(), seed_mask_words.data(),
                nullptr, nullptr, seed_ok.data(),
            };
            read_batch_scores(scores, next, {}, [](const auto&... xs) { mx::eval(xs...); },
                              vocab, "prefill", &seed_sample);
            for (size_t i = 0; i < seed_slots.size(); ++i) {
                if (!seed_ok[i]) {
                    throw std::runtime_error((seed_params[i].flags & sampling::flag_mask)
                                                 ? "sampling found no finite allowed token"
                                                 : "non-finite text logits");
                }
            }
        } else {
            read_batch_scores(scores, next, {}, [](const auto&... xs) { mx::eval(xs...); }, vocab);
        }
        for (size_t i = 0; i < next.size(); ++i) {
            seeds[seed_slots[i]] = next[i];
        }
        if (model.dense_27b) {
            ++qwen27_prefill_phases[4];
            qwen27_prefill_phases[6] += elapsed_ns(phase);
        }
    }
    if (glm_embedded) {
        // One cohort observation folds every session's NextN rows with a single
        // fused norm launch and joined projections when the segments allow it.
        std::vector<glm_mtp::ObserveView> observe_views;
        observe_views.reserve(views.size());
        for (size_t i = 0; i < views.size(); ++i) {
            if (glm_raw[i]) {
                const auto& view = views[i];
                observe_views.push_back({&*view.session.glm_mtp_state, *glm_raw[i],
                                         view.slice(*glm_embedded), view.tokens.front()});
            }
        }
        if (!observe_views.empty()) {
            glm_mtp::observe_cohort(model.weights, observe_views);
        }
    }
}

void decode_inkling2_lanes(std::span<const DecodeLane> lanes, std::span<uint32_t> next,
                          std::span<float> margins, const Model& model,
                          const BatchSampling* sample = nullptr) {
    const auto plan = precision::current().effective();
    if ((plan & ~(precision::c_verify_nax_sdpa | precision::k_inkling2_rot4_kv)) != precision::exact ||
        lanes.empty() || lanes.size() > 4 || !next.data()) {
        throw std::invalid_argument("invalid Inkling 2 decode plan or width");
    }
    std::vector<inkling2::Inkling2Session*> sessions;
    std::array<int32_t, 4> tokens{};
    std::array<int, 4> start_positions{};
    for (size_t i = 0; i < lanes.size(); ++i) {
        const auto& lane = lanes[i];
        auto* state = lane.session;
        if (!state || &state->model != &model ||
            std::find(sessions.begin(), sessions.end(), &*state->inkling2) != sessions.end()) {
            throw std::invalid_argument("invalid Inkling 2 decode lane");
        }
        inkling2_validate(*state, {&lane.token, 1}, &lane.position, 1);
        start_positions[i] = state->inkling2->position();
        sessions.push_back(&*state->inkling2);
        tokens[i] = static_cast<int32_t>(lane.token);
    }
    auto scores = inkling2::forward_decode_batch(*model.inkling2, sessions, {tokens.data(), lanes.size()}, plan);
    for (size_t i = 0; i < lanes.size(); ++i) {
        auto* state = lanes[i].session;
        if (state->inkling2_dflash2 && state->inkling2_dflash2->valid) {
            int valid_tail = 0;
            auto ext_taps = state->inkling2->take_external_taps(&valid_tail);
            state->inkling2_dflash2->commit_taps(
                std::move(ext_taps), start_positions[i], 1, false, valid_tail);
            if (!state->inkling2_dflash2->valid) {
                state->inkling2->clear_external_taps();
            }
        }
        if (state->history_copy) state->history_copy->append({&lanes[i].token, 1});
    }
    read_batch_scores(scores, next, margins, [](const auto&... out) { mx::eval(out...); },
                      model.inkling2->config.unpadded_vocab_size, "Inkling 2", sample);
}

void decode_nemochonk_lanes(std::span<const DecodeLane> lanes, std::span<uint32_t> next,
                            std::span<float> margins, const Model& model,
                            const BatchSampling* sample = nullptr) {
    const auto plan = precision::current().effective();
    if (plan != precision::exact || lanes.empty() || lanes.size() > MAX_WIDE_DECODE_LANES || !next.data()) {
        throw std::invalid_argument("invalid NemoChonk decode plan or width");
    }
    std::vector<nemochonk::NemoChonkSession*> sessions;
    sessions.reserve(lanes.size());
    std::array<uint32_t, MAX_WIDE_DECODE_LANES> tokens{};
    for (size_t i = 0; i < lanes.size(); ++i) {
        const auto& lane = lanes[i];
        auto* state = lane.session;
        if (!state || &state->model != &model || !state->nemochonk ||
            std::find(sessions.begin(), sessions.end(), &*state->nemochonk) != sessions.end()) {
            throw std::invalid_argument("invalid NemoChonk decode lane");
        }
        nemochonk_validate(*state, {&lane.token, 1}, &lane.position, 1);
        sessions.push_back(&*state->nemochonk);
        tokens[i] = lane.token;
    }
    auto scores = nemochonk::forward_decode_batch(*model.nemochonk, sessions, {tokens.data(), lanes.size()});
    read_batch_scores(scores, next, margins, [](const auto&... out) { mx::eval(out...); },
                      model.nemochonk->cfg.vocab_size, "NemoChonk", sample);
}

void decode_ernie55_lanes(std::span<const DecodeLane> lanes, std::span<uint32_t> next,
                          std::span<float> margins, const Model& model,
                          const BatchSampling* sample = nullptr) {
    const auto plan = precision::current().effective();
    if (plan != precision::exact || lanes.empty() || lanes.size() > 4 || !next.data()) {
        throw std::invalid_argument("invalid ERNIE 5.5 decode plan or width");
    }
    std::vector<ernie55::Ernie55Session*> sessions;
    std::array<int32_t, 4> tokens{};
    for (size_t i = 0; i < lanes.size(); ++i) {
        const auto& lane = lanes[i];
        auto* state = lane.session;
        if (!state || &state->model != &model ||
            std::find(sessions.begin(), sessions.end(), &*state->ernie55) != sessions.end()) {
            throw std::invalid_argument("invalid ERNIE 5.5 decode lane");
        }
        ernie55_validate(*state, {&lane.token, 1}, &lane.position, 1);
        sessions.push_back(&*state->ernie55);
        tokens[i] = static_cast<int32_t>(lane.token);
    }
    auto scores = ernie55::forward_decode_batch(
        *model.ernie55, sessions, {tokens.data(), lanes.size()}, plan,
        (precision::current().plan & precision::c_ernie55_prefill) == 0);
    for (const auto& lane : lanes) {
        if (lane.session->history_copy) lane.session->history_copy->append({&lane.token, 1});
    }
    read_batch_scores(scores, next, margins, [](const auto&... out) { mx::eval(out...); },
                      model.ernie55->config.vocab_size, "ERNIE 5.5", sample);
}

void decode_bailing_lanes(std::span<const DecodeLane> lanes, std::span<uint32_t> next,
                          std::span<float> margins, const Model& model,
                          const BatchSampling* sample = nullptr) {
    const auto plan = precision::current().effective();
    if (plan != precision::exact || lanes.empty() || lanes.size() > 4 || !next.data()) {
        throw std::invalid_argument("invalid Bailing decode plan or width");
    }
    std::vector<bailing::BailingSession*> sessions;
    std::array<int32_t, 4> tokens{};
    for (size_t i = 0; i < lanes.size(); ++i) {
        const auto& lane = lanes[i];
        auto* state = lane.session;
        if (!state || &state->model != &model ||
            std::find(sessions.begin(), sessions.end(), &*state->bailing) != sessions.end()) {
            throw std::invalid_argument("invalid Bailing decode lane");
        }
        bailing_validate(*state, {&lane.token, 1}, &lane.position, 1);
        sessions.push_back(&*state->bailing);
        tokens[i] = static_cast<int32_t>(lane.token);
    }
    auto scores = bailing::forward_decode_batch(*model.bailing, sessions, {tokens.data(), lanes.size()}, plan);
    for (const auto& lane : lanes) {
        lane.session->append_bailing_copy({&lane.token, 1});
    }
    read_batch_scores(scores, next, margins, [](const auto&... out) { mx::eval(out...); },
                      model.bailing->config.vocab_size, "Bailing", sample);
}

void decode_deepseek_lanes(std::span<const DecodeLane> lanes, std::span<uint32_t> next,
                           std::span<float> margins, const Model& model,
                          const BatchSampling* sample = nullptr) {
    const auto plan = precision::current().effective();
    if (!deepseek_plan_supported(plan) || lanes.empty() || lanes.size() > dsv41::MAX_DECODE_LANES) {
        throw std::invalid_argument("invalid DeepSeek decode plan or width");
    }
    std::vector<dsv41::Session*> sessions;
    std::vector<int32_t> tokens;
    std::vector<DeepSeekEngramLane> inputs;
    tokens.reserve(lanes.size());
    bool any_multimodal = false;
    for (const auto& lane : lanes) {
        const auto* state = lane.session;
        if (!state || &state->model != &model || !state->deepseek ||
            std::find(sessions.begin(), sessions.end(), &*state->deepseek) != sessions.end()) {
            throw std::invalid_argument("invalid DeepSeek decode lane");
        }
        deepseek_validate(*state, {&lane.token, 1}, &lane.position, false);
        any_multimodal = any_multimodal || state->deepseek->is_multimodal();
        sessions.push_back(&*lane.session->deepseek);
        tokens.push_back(static_cast<int32_t>(lane.token));
        inputs.push_back(deepseek_lane(*sessions.back(), {&tokens.back(), 1}));
    }
    const auto engram = deepseek_engram(model, inputs);
    Array scores(0.0f);
    const auto image_mask = deepseek_image_mask(model, tokens);
    const bool maintain_dspark = !any_multimodal && deepseek_dspark_maintain(*model.deepseek);
    dsv41::forward_decode_batch(*model.deepseek, sessions, tokens,
                               image_mask.empty() ? nullptr : &image_mask, &engram,
                               plan, scores, maintain_dspark);
    auto& first = *lanes.front().session;
    if (first.capture_slot >= 0) {
        first.captured[static_cast<size_t>(first.capture_slot)] =
            mx::slice(scores, {0, 0}, {1, model.deepseek->config.vocab_size});
    }
    dsv41::profile_decode_readout(*sessions.front(), [&] {
        read_batch_scores(scores, next, margins, [](const auto&... out) { mx::eval(out...); },
                          model.deepseek->config.vocab_size, "DeepSeek", sample);
    });
    for (const auto& lane : lanes) {
        lane.session->deepseek_copy_window = {};
        lane.session->deepseek_dspark_budget = {};
        lane.session->copy_streak_active = false;
        if (lane.session->deepseek_copy && !lane.session->deepseek->is_multimodal()) {
            lane.session->deepseek_copy->append({&lane.token, 1});
        }
    }
}

void decode_glm_lanes(std::span<const DecodeLane> lanes, std::span<uint32_t> next,
                      std::span<float> margins, uint32_t flags,
                      uint32_t async_interval, bool allow_fast_weights = true,
                      const BatchSampling* sample = nullptr) {
    const auto width = lanes.size();
    if (width < 2 || width > glm53::max_batch_lanes || !lanes.front().session ||
        async_interval == 0) {
        throw std::invalid_argument("GLM batch decode needs 2 to 8 ready sessions");
    }
    const auto& model = lanes.front().session->model;
    if (!model.glm) {
        throw std::invalid_argument("GLM batch decode requires a GLM model");
    }
    std::array<uint32_t, glm53::max_batch_lanes> tokens{};
    std::array<std::span<glm53::Cache>, glm53::max_batch_lanes> caches;
    bool any_mtp = false;
    int first_sparse = -1;
    for (int i = 0; i < glm53::layers; ++i) {
        if (glm53::sparse(i)) {
            first_sparse = i;
            break;
        }
    }
    for (size_t lane = 0; lane < width; ++lane) {
        const auto& input = lanes[lane];
        if (!input.session || &input.session->model != &model || input.token >= glm53::vocabulary ||
            input.position < 0 ||
            std::any_of(lanes.begin(), lanes.begin() + lane, [&](const auto& earlier) {
                return earlier.session == input.session;
            })) {
            throw std::invalid_argument("invalid GLM batch session or token");
        }
        tokens[lane] = input.token;
        caches[lane] = input.session->glm;
        if (input.session->glm_mtp_state && input.session->glm_mtp_state->valid) {
            auto& head = *input.session->glm_mtp_state;
            const int trunk_len = first_sparse >= 0 ? input.session->glm[first_sparse].latent.size() : 0;
            const bool synced = !input.session->fold_suppressed &&
                (trunk_len == 0
                    ? (!head.pending && !head.drafted_input && head.cache.latent.size() == 0)
                    : (head.pending &&
                       head.cache.latent.size() == (head.drafted_input ? trunk_len : (trunk_len - 1)) &&
                       (!head.drafted_input || *head.drafted_input == input.token)));
            if (!synced) {
                glm_mtp::invalidate(head);
            } else {
                any_mtp = true;
            }
        }
    }
    struct InvalidateMtpOnExit {
        std::span<const DecodeLane> lanes;
        bool armed = false;
        ~InvalidateMtpOnExit() {
            if (!armed) return;
            for (const auto& lane : lanes) {
                if (lane.session) {
                    lane.session->leave_mtp();
                }
            }
        }
    } mtp_guard{lanes, false};
    std::optional<mx::config::ScopedUpdate> tf32;
    glm_exact_fp32_scope(tf32);
    auto x = glm_embedding(model, {tokens.data(), width});
    glm_schedule::Decode schedule(flags, async_interval);
    const bool use_fast_weights = precision::detail::active
        ? (precision::current().effective() & precision::w_mask) != 0
        : allow_fast_weights;
    const DecodeHotWeightsScope hot(model.weights, true, width, use_fast_weights);
    std::optional<Array> raw;
    mtp_guard.armed = true;
    auto scores = glm53::batch_decode(model.weights, *model.glm, {caches.data(), width},
                                     x, schedule, any_mtp ? &raw : nullptr);
    read_batch_scores(scores, next, margins, [&](const auto&... outputs) {
        ++glm_schedule::counts.readout_sync;
        if (schedule.grouped()) {
            schedule.readout(outputs...);
        } else {
            mx::eval(outputs...);
        }
    }, glm53::vocabulary, "batch", sample);
    const auto lane_ok = [&](size_t lane) {
        if (sample) {
            return sample->ok[lane] != 0;
        }
        const auto& ctx = precision::current();
        if (ctx.health && lane < ctx.health_lanes) {
            return ctx.health[lane].finite != 0;
        }
        return true;
    };
    for (size_t lane = 0; lane < width; ++lane) {
        if (!lane_ok(lane)) {
            lanes[lane].session->leave_mtp();
        }
    }
    if (raw) {
        std::vector<glm_mtp::ObserveView> views;
        views.reserve(width);
        for (size_t lane = 0; lane < width; ++lane) {
            auto& session = *lanes[lane].session;
            if (!session.glm_mtp_state || !session.glm_mtp_state->valid) {
                continue;
            }
            const int row = static_cast<int>(lane);
            views.push_back({&*session.glm_mtp_state,
                             mx::slice(*raw, {row, 0}, {row + 1, glm53::hidden}),
                             mx::slice(x, {row, 0}, {row + 1, glm53::hidden}),
                             tokens[lane]});
        }
        if (!views.empty()) {
            glm_mtp::observe_cohort(model.weights, views);
        }
    }
    mtp_guard.armed = false;
}

void decode_qwen27_lanes(std::span<const DecodeLane> lanes, std::span<uint32_t> next,
                  std::span<float> margins, const BatchSampling* sample = nullptr) {
    constexpr size_t max_lanes = MAX_WIDE_DECODE_LANES;
    const auto width = lanes.size();
    if (width < 2 || width > max_lanes || !lanes.front().session) {
        throw std::invalid_argument("batch decode needs 2 to 8 ready sessions");
    }
    const auto& model = lanes.front().session->model;
    if (!model.dense_27b || mx::default_device() != mx::Device::gpu) {
        throw std::invalid_argument("batch decode requires Qwen 27B on GPU");
    }
    const auto& w = model.weights;
    const auto embed_vocab = static_cast<uint32_t>(w.embedding_vocab(embedding_name));
    std::array<uint32_t, max_lanes> tokens{};
    for (size_t lane = 0; lane < width; ++lane) {
        const auto& input = lanes[lane];
        if (!input.session || &input.session->model != &model || input.token >= embed_vocab ||
            input.position < 0 ||
            std::any_of(lanes.begin(), lanes.begin() + lane, [&](const auto& earlier) {
                return earlier.session == input.session;
            })) {
            throw std::invalid_argument("invalid or repeated batch session");
        }
        tokens[lane] = input.token;
        if (input.session->qwen27_dflash2) {
            const bool was_valid = input.session->qwen27_dflash2->valid;
            input.session->qwen27_dflash2->invalidate();
            if (was_valid && input.session->history_copy) {
                input.session->history_copy->restart(0);
            }
        }
        if (input.session->mtp && input.session->mtp->valid) {
            const auto& head = *input.session->mtp;
            const bool synced = !input.session->fold_suppressed &&
                (input.position == 0 ? !head.pending
                                     : (head.pending && head.pending_position == input.position - 1));
            if (!synced) {
                input.session->mtp->invalidate();
            }
        }
    }

    struct InvalidateMtpOnExit {
        std::span<const DecodeLane> lanes;
        bool armed = false;
        ~InvalidateMtpOnExit() {
            if (!armed) return;
            for (const auto& lane : lanes) {
                if (lane.session) {
                    lane.session->leave_mtp();
                }
            }
        }
    } mtp_guard{lanes, false};
    auto x = embedding(w, {tokens.data(), width}, {}, embedding_name, model.stream_count());
    if (x.dtype() != mx::bfloat16) {
        throw std::runtime_error("batch decode requires BF16 activations");
    }
    const int layers = static_cast<int>(model.layers.size());
    const auto map_lanes = [width](const Array& rows, auto&& apply) {
        std::vector<Array> results;
        results.reserve(width);
        for (int i = 0; i < static_cast<int>(width); ++i) {
            results.push_back(apply(i, mx::slice(rows, {i, 0}, {i + 1, rows.shape(1)})));
        }
        return mx::concatenate(std::move(results), 0);
    };

    const auto* setting = std::getenv("VESPERFORGE_QWEN27_SHARED_ATTENTION");
    const bool shared_attention = !setting || std::string_view(setting) == "1";
    std::array<qwen35::AttentionLane, max_lanes> attention_lanes{};
    qwen35::DecodeEvaluation pending(8, layers, width);
    mtp_guard.armed = true;
    for (int i = 0; i < layers; ++i) {
        const auto& layer = model.layers[i];
        x = qwen35::block_with_attention(w, layer.prefix, x, [&](const Array& input) {
            if (shared_attention) {
                for (size_t lane = 0; lane < width; ++lane) {
                    attention_lanes[lane] = {&lanes[lane].session->layers[i].dense, lanes[lane].position};
                }
                return qwen35::batch_attention(w, layer.prefix, layer.linear, input,
                    {attention_lanes.data(), width}, model.rotary, true);
            }
            return map_lanes(input, [&](size_t lane, const Array& row) {
                const int32_t position = lanes[lane].position;
                const int32_t positions[] = {position, position, position};
                auto& cache = lanes[lane].session->layers[i].dense;
                return qwen35::attention_block(w, layer.prefix, layer.linear, row,
                    Array(positions, {1, 3}, mx::int32), cache, model.rotary);
            });
        }, true);
        for (const auto& lane : lanes) {
            pending.keep(lane.session->layers[i].dense);
        }
        pending.submit(i + 1, x);
        if (width < flash_batch_counts.shared_layers_by_width.size()) {
            ++flash_batch_counts.shared_layers_by_width[width];
        }
    }
    auto normed = qwen35::norm(w, x, qwen35::norm_name);
    auto scores = w.linear(normed, head_name, true);
    const int vocab = w.projection_rows(head_name);
    read_batch_scores(scores, next, margins, [&](const auto&... outputs) {
        pending.finish(outputs...);
    }, vocab, "batch", sample);
    const auto lane_ok = [&](size_t lane) {
        if (sample) {
            return sample->ok[lane] != 0;
        }
        const auto& ctx = precision::current();
        if (ctx.health && lane < ctx.health_lanes) {
            return ctx.health[lane].finite != 0;
        }
        return true;
    };
    for (size_t lane = 0; lane < width; ++lane) {
        auto& session = *lanes[lane].session;
        if (!lane_ok(lane)) {
            session.leave_mtp();
            continue;
        }
        if (!session.mtp || !session.mtp->valid) {
            continue;
        }
        const int row = static_cast<int>(lane);
        const auto& head_src = session.mtp->options.pre_norm_hidden ? x : normed;
        const int32_t pos = lanes[lane].position;
        const int32_t pos_row[] = {pos, pos, pos};
        qwen27_mtp::observe(
            w, qwen27_mtp::qwen27, model.rotary, *session.mtp,
            qwen27_mtp::rows(head_src, row, row + 1),
            Array(&tokens[lane], {1}, mx::uint32),
            Array(pos_row, {1, 3}, mx::int32),
            pos);
        session.mtp->shortlist.commit({&tokens[lane], 1}, pos);
    }
    mtp_guard.armed = false;
    if (width < flash_batch_counts.ticks_by_width.size()) {
        ++flash_batch_counts.ticks_by_width[width];
    }
}

// One MTP verification step of a Dense Qwen session.
struct MtpStep {
    uint32_t tokens[flash_mtp::max_verify_rows];  // Committed trunk tokens in output order.
    uint32_t count;      // Committed tokens: 1 up to the verified rows.
    uint32_t draft;      // Head proposal for the token after tokens[count - 1].
};

// The observed layout adds the top-token probability to the usual finite flag and argmax.
Array mtp_readout(const Array& scores, bool observed) {
    if (!observed) {
        return verify_readout(scores);
    }
    const auto health = health_arrays(scores);
    const auto probability = mx::exp(health.top1 - health.lse);
    return mx::stack({mx::astype(health.finite, mx::uint32), health.argmax,
                      mx::view(probability, mx::uint32)}, 1);
}

uint32_t host_argmax(const float* scores, size_t vocab) {
    return static_cast<uint32_t>(std::max_element(scores, scores + vocab) - scores);
}

std::pair<bool, uint32_t> masked_greedy_row(const Array& row_scores,
                                            std::span<const uint32_t> mask_words) {
    sampling::Params p{};
    p.temperature = 0.0f;
    p.flags = sampling::flag_mask;
    auto out = sampling::sample_readout(row_scores, {&p, 1}, mask_words);
    mx::eval(out);
    const auto* w = out.data<uint32_t>();
    return {w[0] != 0u, w[1]};
}

// Verify [tok0, draft1] at positions [position, position + 1] with one shared
// weight read per projection. Every projection takes the exact-lane route
// (`row_exact_qmv` or batched M=1 QMV), whose rows match one-token QMV bit for
// bit. Recurrent layers advance row by row through the plain one-token update
// (S0 -> S1 -> S2) and keep the S1 handles. Full attention appends both K/V
// rows once and reads each row's causal prefix with the one-token SDPA.
// Acceptance keeps S2 and length + 2. Rejection points the caches back at S1
// and length + 1, so the trunk state equals that of one plain decode step.
void verify_mtp2(Session& session, uint32_t tok0, uint32_t draft1, int32_t position,
                 MtpStep& result, std::span<float> logits, float* probabilities = nullptr,
                 const GreedyGrammarOracle* grammar = nullptr) {
    const auto& model = session.model;
    if (!model.dense_27b || mx::default_device() != mx::Device::gpu) {
        throw std::invalid_argument("MTP verification requires Dense Qwen on GPU");
    }
    if (!session.mtp || !session.mtp->valid || !session.mtp->pending || !session.mtp->consumed) {
        throw std::logic_error("MTP verification needs a drafted session");
    }
    auto& head = *session.mtp;
    if (head.pending_position + 1 != position) {
        throw std::invalid_argument("MTP verification position does not follow the head");
    }
    const auto& w = model.weights;
    const auto embed_vocab = static_cast<uint32_t>(w.embedding_vocab(embedding_name));
    const auto vocab = static_cast<uint32_t>(w.projection_rows(head_name));
    if (tok0 >= embed_vocab || draft1 >= embed_vocab) {
        throw std::invalid_argument("MTP verification token exceeds the vocabulary");
    }
    if (!logits.empty() && logits.size() != 2 * static_cast<size_t>(vocab)) {
        throw std::invalid_argument("MTP verification logits need two vocabulary rows");
    }
    const uint32_t ids[] = {tok0, draft1};
    auto x = embedding(w, ids, {}, embedding_name, model.stream_count());
    if (x.dtype() != mx::bfloat16) {
        throw std::runtime_error("MTP verification requires BF16 activations");
    }
    const int32_t position_rows[] = {position, position, position,
                                     position + 1, position + 1, position + 1};
    const Array positions(position_rows, {2, 3}, mx::int32);

    struct Savepoint {
        std::optional<Array> conv_tail;
        std::optional<Array> recurrent;
        int length = 0;
    };
    const int layers = static_cast<int>(model.layers.size());
    std::vector<Savepoint> saved(layers);
    const bool has_grammar = grammar != nullptr && static_cast<bool>(*grammar);
    if (has_grammar && (!logits.empty() || probabilities != nullptr)) {
        throw std::invalid_argument("constrained MTP verification does not support logits or probabilities readout");
    }
    const auto before = (probabilities || has_grammar) ? std::optional{session.capture_trunk()} : std::nullopt;
    qwen35::DecodeEvaluation pending(8, layers, 3);
    for (int i = 0; i < layers; ++i) {
        const auto& layer = model.layers[i];
        auto& cache = session.layers[i].dense;
        x = qwen35::block_with_attention(w, layer.prefix, x, [&](const Array& input) {
            if (layer.linear) {
                const auto name = layer.prefix + ".linear_attn";
                const auto projected = attention_detail::delta_inputs(w, name, input, true);
                AttentionCache* const delta = &cache.delta;
                if (auto both = attention_detail::delta_state_rows(
                        w, name, projected, {&delta, 1}, 2,
                        attention_detail::DeltaVariant::DenseQwen, gdn::decode_enabled(),
                        [&](int, int, const AttentionCache& row0) {
                            saved[i].conv_tail = row0.conv_tail;
                            saved[i].recurrent = row0.recurrent;
                        })) {
                    return w.linear(*both, name + ".out_proj", true);
                }
                auto first = attention_detail::delta_state(
                    w, name, projected.lane(0), cache.delta,
                    attention_detail::DeltaVariant::DenseQwen, gdn::decode_enabled());
                saved[i].conv_tail = cache.delta.conv_tail;
                saved[i].recurrent = cache.delta.recurrent;
                pending.keep(*saved[i].conv_tail);
                pending.keep(*saved[i].recurrent);
                auto second = attention_detail::delta_state(
                    w, name, projected.lane(1), cache.delta,
                    attention_detail::DeltaVariant::DenseQwen, gdn::decode_enabled());
                return w.linear(mx::concatenate({first, second}, 0), name + ".out_proj", true);
            }
            const auto name = layer.prefix + ".self_attn";
            saved[i].length = cache.length;
            auto state = qwen35::full_state_pair(w, name, qwen35::full_inputs(w, name, input, true),
                                                 positions, cache, model.rotary,
                                                 head.options.causal_pair_sdpa);
            return w.linear(state, name + ".o_proj", true);
        }, true);
        pending.keep(cache);
        pending.submit(i + 1, x);
    }
    auto normed = qwen35::norm(w, x, qwen35::norm_name);
    auto scores = w.linear(normed, head_name, true);
    if (scores.shape() != mx::Shape{2, static_cast<int>(vocab)}) {
        throw std::runtime_error("invalid MTP verification logits shape");
    }
    uint32_t verified0 = 0;
    uint32_t verified1 = 0;
    bool accepted = false;
    if (has_grammar) {
        auto readout = mtp_readout(scores, probabilities != nullptr);
        pending.finish(readout, scores);
        ++verify_device_readouts;
        const auto* words = readout.data<uint32_t>();
        const int stride = readout.shape(1);
        std::vector<uint32_t> mask_scratch;
        const auto fail_nonfinite = [&] {
            if (before) {
                session.restore_trunk(*before);
            }
            if (probabilities) {
                head.invalidate();
                result = {{}, 0, UINT32_MAX};
                return false;
            }
            throw NonFiniteMtpLogits();
        };
        const auto r0 = resolve_greedy_constrained_row(
            scores, 0, 0, words[0] != 0u, words[1], *grammar, mask_scratch, masked_greedy_row);
        if (!r0.ok) {
            if (!fail_nonfinite()) return;
        }
        verified0 = r0.token;
        if (probabilities) {
            probabilities[0] = std::bit_cast<float>(words[2]);
        }
        accepted = verified0 == draft1 && !session.stops(verified0);
        if (accepted) {
            const auto r1 = resolve_greedy_constrained_row(
                scores, 0, 1, words[stride] != 0u, words[stride + 1], *grammar, mask_scratch, masked_greedy_row);
            if (!r1.ok) {
                if (!fail_nonfinite()) return;
            }
            verified1 = r1.token;
            if (probabilities) {
                probabilities[1] = std::bit_cast<float>(words[stride + 2]);
            }
        }
    } else if (logits.empty() && (probabilities || !host_verify_readout())) {
        auto readout = mtp_readout(scores, probabilities != nullptr);
        pending.finish(readout);
        ++verify_device_readouts;
        const auto* words = readout.data<uint32_t>();
        const int stride = readout.shape(1);
        if (!words[0] || !words[stride]) {
            if (before) {
                session.restore_trunk(*before);
                head.invalidate();
                result = {{}, 0, UINT32_MAX};
                return;
            }
            throw NonFiniteMtpLogits();
        }
        verified0 = words[1];
        verified1 = words[stride + 1];
        if (probabilities) {
            probabilities[0] = std::bit_cast<float>(words[2]);
            probabilities[1] = std::bit_cast<float>(words[stride + 2]);
        }
        accepted = verified0 == draft1 && !session.stops(verified0);
    } else {
        // Host readout matches the one-token path: FP32 copy, first maximum.
        auto host_scores = mx::astype(scores, mx::float32);
        pending.finish(host_scores);
        const float* row_scores = host_scores.data<float>();
        if (!std::all_of(row_scores, row_scores + 2 * vocab, [](float v) { return std::isfinite(v); })) {
            throw NonFiniteMtpLogits();
        }
        if (!logits.empty()) {
            std::copy_n(row_scores, logits.size(), logits.data());
        }
        verified0 = host_argmax(row_scores, vocab);
        verified1 = host_argmax(row_scores + vocab, vocab);
        accepted = verified0 == draft1 && !session.stops(verified0);
    }
    for (int i = 0; i < layers; ++i) {
        auto& cache = session.layers[i].dense;
        if (model.layers[i].linear) {
            if (!accepted) {
                cache.delta.conv_tail = std::move(saved[i].conv_tail);
                cache.delta.recurrent = std::move(saved[i].recurrent);
            }
        } else {
            // The rejected row stays beyond the logical length and is overwritten next.
            cache.length = saved[i].length + (accepted ? 2 : 1);
        }
    }
    ++head.stats.verify_steps;
    const auto head_input = head.options.pre_norm_hidden ? x : normed;
    qwen27_mtp::Pairs pairs{head_input, Array(verified0), positions};
    if (accepted) {
        ++head.stats.accepted;
        result.tokens[0] = draft1;
        result.tokens[1] = verified1;
        result.count = 2;
        const uint32_t next_ids[] = {draft1, verified1};
        pairs.tokens = Array(next_ids, {2}, mx::uint32);
    } else {
        result.tokens[0] = verified0;
        result.tokens[1] = verified0;
        result.count = 1;
        pairs.hidden = qwen27_mtp::rows(head_input, 0, 1);
        pairs.tokens = Array(&verified0, {1}, mx::uint32);
        pairs.positions = mx::slice(positions, {0, 0}, {1, 3});
    }
    head.stats.committed += result.count;
    auto shortlist = head.shortlist;
    shortlist.commit({result.tokens, result.count}, position + 1);
    auto draft = qwen27_mtp::draft(w, qwen27_mtp::qwen27, model.rotary, head, pairs, shortlist.tier());
    const int last = static_cast<int>(result.count) - 1;
    head.pending = qwen27_mtp::own_row(head_input, last);
    head.pending_position = position + last;
    head.consumed = true;
    std::vector<Array> roots{draft};
    qwen27_mtp::retain(roots, head);
    mx::eval(std::move(roots));
    head.shortlist = shortlist;
    result.draft = draft.item<uint32_t>();
}

// Fold the newest trunk row with `token` and propose the token after it.
uint32_t mtp_draft(Session& session, uint32_t token) {
    const auto& model = session.model;
    if (!session.mtp || !session.mtp->valid || !session.mtp->pending || session.mtp->consumed) {
        throw std::logic_error("MTP draft needs an undrafted trunk row");
    }
    auto& head = *session.mtp;
    if (token >= static_cast<uint32_t>(model.weights.embedding_vocab(embedding_name))) {
        throw std::invalid_argument("MTP draft token exceeds the vocabulary");
    }
    const int32_t p = head.pending_position;
    const int32_t position_row[] = {p, p, p};
    std::array<std::weak_ptr<Array::Data>, 2> kv;
    if (head.kv.keys) {
        kv = {head.kv.keys->data_shared_ptr(), head.kv.values->data_shared_ptr()};
    }
    auto shortlist = head.shortlist;
    shortlist.commit({&token, 1}, head.pending_position + 1);
    qwen27_mtp::Pairs pairs{*head.pending, Array(&token, {1}, mx::uint32),
                            Array(position_row, {1, 3}, mx::int32)};
    auto draft = qwen27_mtp::draft(model.weights, qwen27_mtp::qwen27, model.rotary, head, pairs,
                                   shortlist.tier());
    head.consumed = true;
    std::vector<Array> roots{draft};
    qwen27_mtp::retain(roots, head);
    // The prefill can still hold the head KV. Its append would then copy both buffers, 4 GiB at 1M
    // rows, so wait for that work. Check after the graph is built, when it has usually finished.
    if (std::any_of(kv.begin(), kv.end(), [](const auto& data) { return data.use_count() > 1; })) {
        mx::synchronize();
    }
    mx::eval(std::move(roots));
    head.shortlist = shortlist;
    return draft.item<uint32_t>();
}

uint32_t qwen27_mtp_draft_sampled(Session& session, uint32_t token, const sampling::Params& sample,
                                  std::span<const uint32_t> mask_words,
                                  std::span<const uint32_t> seen_words) {
    const auto& model = session.model;
    if (!model.dense_27b || mx::default_device() != mx::Device::gpu) {
        throw std::invalid_argument("sampled MTP draft requires Dense Qwen on GPU");
    }
    if (!session.mtp || !session.mtp->valid || !session.mtp->pending || session.mtp->consumed) {
        throw std::logic_error("MTP draft needs an undrafted trunk row");
    }
    if (!std::isfinite(sample.temperature) || !(sample.temperature > 0.0f)) {
        throw std::invalid_argument("sampled MTP draft requires finite positive temperature");
    }
    auto& head = *session.mtp;
    if (token >= static_cast<uint32_t>(model.weights.embedding_vocab(embedding_name))) {
        throw std::invalid_argument("MTP draft token exceeds the vocabulary");
    }
    const int32_t p = head.pending_position;
    const int32_t position_row[] = {p, p, p};
    std::array<std::weak_ptr<Array::Data>, 2> kv;
    if (head.kv.keys) {
        kv = {head.kv.keys->data_shared_ptr(), head.kv.values->data_shared_ptr()};
    }
    const int kv_len_before = head.kv.length;
    const auto stats_before = head.stats;
    qwen27_mtp::Pairs pairs{*head.pending, Array(&token, {1}, mx::uint32),
                            Array(position_row, {1, 3}, mx::int32)};
    auto scores = qwen27_mtp::draft_full_scores(model.weights, qwen27_mtp::qwen27, model.rotary, head, pairs);
    auto drafted = sampling::sample_draft_probs(scores, sample, mask_words, seen_words);
    std::vector<Array> roots{drafted.readout, drafted.q_probs};
    qwen27_mtp::retain(roots, head);
    if (std::any_of(kv.begin(), kv.end(), [](const auto& data) { return data.use_count() > 1; })) {
        mx::synchronize();
    }
    mx::eval(std::move(roots));
    const auto* out = drafted.readout.data<uint32_t>();
    if (!out[0]) {
        head.kv.length = kv_len_before;
        head.stats = stats_before;
        head.sampled_draft.reset();
        throw NonFiniteMtpLogits();
    }
    const uint32_t draft_id = out[1];
    head.consumed = true;
    head.sampled_draft = qwen27_mtp::SampledDraft{std::move(drafted.q_probs), draft_id, sample.abs_pos};
    return draft_id;
}

void verify_mtp2_sampled(Session& session, uint32_t tok0, uint32_t draft1, int32_t position,
                         uint32_t max_rows, const sampling::Params& sample,
                         std::span<const uint32_t> seen0_words, MtpStep& result,
                         const GreedyGrammarOracle* grammar = nullptr) {
    const auto& model = session.model;
    if (!model.dense_27b || mx::default_device() != mx::Device::gpu) {
        throw std::invalid_argument("sampled MTP verification requires Dense Qwen on GPU");
    }
    if (max_rows < 2) {
        throw std::invalid_argument("MTP verification needs room for two rows");
    }
    if (!std::isfinite(sample.temperature) || !(sample.temperature > 0.0f) ||
        !std::isfinite(sample.presence_penalty)) {
        throw std::invalid_argument("sampled MTP verification requires finite sampling parameters");
    }
    if (!session.mtp || !session.mtp->valid || !session.mtp->pending || !session.mtp->consumed) {
        throw std::logic_error("MTP verification needs a drafted session");
    }
    auto& head = *session.mtp;
    if (head.pending_position + 1 != position) {
        throw std::invalid_argument("MTP verification position does not follow the head");
    }
    const auto& w = model.weights;
    const auto embed_vocab = static_cast<uint32_t>(w.embedding_vocab(embedding_name));
    const auto vocab = static_cast<uint32_t>(w.projection_rows(head_name));
    if (tok0 >= embed_vocab || draft1 >= embed_vocab) {
        throw std::invalid_argument("MTP verification token exceeds the vocabulary");
    }
    const size_t word_count = (static_cast<size_t>(vocab) + 31u) / 32u;
    const bool has_grammar = grammar != nullptr && static_cast<bool>(*grammar);
    const bool has_seen = (sample.flags & sampling::flag_seen) != 0 && sample.presence_penalty != 0.0f;
    if (has_seen && seen0_words.size() != word_count) {
        throw std::invalid_argument("sampling seen bitmap has the wrong number of words");
    }
    if (!head.sampled_draft || head.sampled_draft->token != draft1 ||
        head.sampled_draft->abs_pos != sample.abs_pos) {
        head.invalidate();
        result = {{}, 0, UINT32_MAX};
        return;
    }
    const Array q_probs = head.sampled_draft->q_probs;

    const uint32_t ids[] = {tok0, draft1};
    auto x = embedding(w, ids, {}, embedding_name, model.stream_count());
    if (x.dtype() != mx::bfloat16) {
        throw std::runtime_error("MTP verification requires BF16 activations");
    }
    const int32_t position_rows[] = {position, position, position,
                                     position + 1, position + 1, position + 1};
    const Array positions(position_rows, {2, 3}, mx::int32);

    struct Savepoint {
        std::optional<Array> conv_tail;
        std::optional<Array> recurrent;
        int length = 0;
    };
    const int layers = static_cast<int>(model.layers.size());
    std::vector<Savepoint> saved(layers);
    const auto before = session.capture_trunk();
    qwen35::DecodeEvaluation pending(8, layers, 3);
    for (int i = 0; i < layers; ++i) {
        const auto& layer = model.layers[i];
        auto& cache = session.layers[i].dense;
        x = qwen35::block_with_attention(w, layer.prefix, x, [&](const Array& input) {
            if (layer.linear) {
                const auto name = layer.prefix + ".linear_attn";
                const auto projected = attention_detail::delta_inputs(w, name, input, true);
                AttentionCache* const delta = &cache.delta;
                if (auto both = attention_detail::delta_state_rows(
                        w, name, projected, {&delta, 1}, 2,
                        attention_detail::DeltaVariant::DenseQwen, gdn::decode_enabled(),
                        [&](int, int, const AttentionCache& row0) {
                            saved[i].conv_tail = row0.conv_tail;
                            saved[i].recurrent = row0.recurrent;
                        })) {
                    return w.linear(*both, name + ".out_proj", true);
                }
                auto first = attention_detail::delta_state(
                    w, name, projected.lane(0), cache.delta,
                    attention_detail::DeltaVariant::DenseQwen, gdn::decode_enabled());
                saved[i].conv_tail = cache.delta.conv_tail;
                saved[i].recurrent = cache.delta.recurrent;
                pending.keep(*saved[i].conv_tail);
                pending.keep(*saved[i].recurrent);
                auto second = attention_detail::delta_state(
                    w, name, projected.lane(1), cache.delta,
                    attention_detail::DeltaVariant::DenseQwen, gdn::decode_enabled());
                return w.linear(mx::concatenate({first, second}, 0), name + ".out_proj", true);
            }
            const auto name = layer.prefix + ".self_attn";
            saved[i].length = cache.length;
            auto state = qwen35::full_state_pair(w, name, qwen35::full_inputs(w, name, input, true),
                                                 positions, cache, model.rotary,
                                                 head.options.causal_pair_sdpa);
            return w.linear(state, name + ".o_proj", true);
        }, true);
        pending.keep(cache);
        pending.submit(i + 1, x);
    }
    auto normed = qwen35::norm(w, x, qwen35::norm_name);
    auto scores = w.linear(normed, head_name, true);
    if (scores.shape() != mx::Shape{2, static_cast<int>(vocab)}) {
        session.restore_trunk(before);
        throw std::runtime_error("invalid MTP verification logits shape");
    }
    const auto head_input = head.options.pre_norm_hidden ? x : normed;
    pending.finish(scores, head_input);

    const auto rollback_all = [&] {
        session.restore_trunk(before);
        head.invalidate();
        result = {{}, 0, UINT32_MAX};
    };

    sampling::Params params0 = sample;
    if (has_grammar) {
        params0.flags |= sampling::flag_mask;
    } else {
        params0.flags &= ~sampling::flag_mask;
    }
    if (!has_seen) {
        params0.flags &= ~sampling::flag_seen;
    }
    std::vector<uint32_t> mask_scratch;
    if (has_grammar) {
        mask_scratch.resize(word_count);
        if (!grammar->fill_mask(grammar->ctx, 0, mask_scratch.data(), word_count)) {
            rollback_all();
            return;
        }
    }
    const auto seen0_span = has_seen ? seen0_words : std::span<const uint32_t>{};
    auto row0_scores = mx::slice(scores, {0, 0}, {1, static_cast<int>(vocab)});
    auto r0 = sampling::rejection_verify_row0(
        row0_scores, q_probs, draft1, params0,
        has_grammar ? std::span<const uint32_t>(mask_scratch) : std::span<const uint32_t>{},
        seen0_span);
    mx::eval(r0);
    const auto* r0_words = r0.data<uint32_t>();
    if (!r0_words[0]) {
        rollback_all();
        return;
    }
    const uint32_t emitted0 = r0_words[2];
    const bool accepted = (r0_words[1] != 0u) && !session.stops(emitted0);
    if (has_grammar && !grammar->advance_token(grammar->ctx, 0, emitted0)) {
        rollback_all();
        return;
    }

    std::vector<uint32_t> seen1_buf;
    uint32_t emitted1 = emitted0;
    if (accepted) {
        sampling::Params params1 = params0;
        params1.abs_pos = sample.abs_pos + 1u;
        if (has_grammar && !grammar->fill_mask(grammar->ctx, 1, mask_scratch.data(), word_count)) {
            rollback_all();
            return;
        }
        std::span<const uint32_t> seen1_span;
        if (has_seen) {
            seen1_buf.assign(seen0_words.begin(), seen0_words.end());
            if ((draft1 >> 5) < seen1_buf.size()) {
                seen1_buf[draft1 >> 5] |= 1u << (draft1 & 31u);
            }
            seen1_span = seen1_buf;
        }
        auto row1_scores = mx::slice(scores, {1, 0}, {2, static_cast<int>(vocab)});
        auto r1 = sampling::sample_readout(
            row1_scores, {&params1, 1},
            has_grammar ? std::span<const uint32_t>(mask_scratch) : std::span<const uint32_t>{},
            seen1_span);
        mx::eval(r1);
        const auto* r1_words = r1.data<uint32_t>();
        if (!r1_words[0]) {
            rollback_all();
            return;
        }
        emitted1 = r1_words[1];
        if (has_grammar && !grammar->advance_token(grammar->ctx, 1, emitted1)) {
            rollback_all();
            return;
        }
    }

    for (int i = 0; i < layers; ++i) {
        auto& cache = session.layers[i].dense;
        if (model.layers[i].linear) {
            if (!accepted) {
                cache.delta.conv_tail = std::move(saved[i].conv_tail);
                cache.delta.recurrent = std::move(saved[i].recurrent);
            }
        } else {
            cache.length = saved[i].length + (accepted ? 2 : 1);
        }
    }

    ++head.stats.verify_steps;
    head.sampled_draft.reset();
    if (accepted) {
        ++head.stats.accepted;
        result.tokens[0] = draft1;
        result.tokens[1] = emitted1;
        result.count = 2;
    } else {
        result.tokens[0] = emitted0;
        result.tokens[1] = emitted0;
        result.count = 1;
    }
    head.stats.committed += result.count;
    result.draft = UINT32_MAX;

    const int last = static_cast<int>(result.count) - 1;
    const uint32_t last_emitted = result.tokens[last];
    if (session.stops(last_emitted) || result.count + 1u >= max_rows) {
        if (result.count == 1u) {
            head.pending = qwen27_mtp::own_row(head_input, 0);
            head.pending_position = position;
            head.consumed = false;
        } else {
            head.invalidate();
        }
        return;
    }

    if (has_grammar) {
        const bool ok_mask = grammar->fill_mask(grammar->ctx, static_cast<int>(result.count),
                                                mask_scratch.data(), word_count);
        const bool any_allowed = ok_mask && std::any_of(mask_scratch.begin(), mask_scratch.end(),
                                                        [](uint32_t word) { return word != 0u; });
        if (!any_allowed) {
            head.invalidate();
            return;
        }
    }

    sampling::Params params_next = params0;
    params_next.abs_pos = sample.abs_pos + static_cast<uint64_t>(result.count);
    std::vector<uint32_t> seen_next_buf;
    std::span<const uint32_t> seen_next_span;
    if (has_seen) {
        seen_next_buf = (result.count == 2u) ? std::move(seen1_buf)
                                             : std::vector<uint32_t>(seen0_words.begin(), seen0_words.end());
        if ((last_emitted >> 5) < seen_next_buf.size()) {
            seen_next_buf[last_emitted >> 5] |= 1u << (last_emitted & 31u);
        }
        seen_next_span = seen_next_buf;
    }

    qwen27_mtp::Pairs pairs{head_input, Array(result.tokens, {static_cast<int>(result.count)}, mx::uint32),
                            positions};
    if (result.count == 1u) {
        pairs.hidden = qwen27_mtp::rows(head_input, 0, 1);
        pairs.positions = mx::slice(positions, {0, 0}, {1, 3});
    }
    const int kv_len_before = head.kv.length;
    const auto stats_before = head.stats;
    auto draft_scores = qwen27_mtp::draft_full_scores(w, qwen27_mtp::qwen27, model.rotary, head, pairs);
    auto drafted = sampling::sample_draft_probs(
        draft_scores, params_next,
        has_grammar ? std::span<const uint32_t>(mask_scratch) : std::span<const uint32_t>{},
        seen_next_span);
    std::vector<Array> roots{drafted.readout, drafted.q_probs};
    qwen27_mtp::retain(roots, head);
    mx::eval(std::move(roots));
    const auto* next_out = drafted.readout.data<uint32_t>();
    if (!next_out[0]) {
        head.kv.length = kv_len_before;
        head.stats = stats_before;
        head.invalidate();
        return;
    }
    const uint32_t next_draft = next_out[1];
    head.pending = qwen27_mtp::own_row(head_input, last);
    head.pending_position = position + last;
    head.consumed = true;
    head.sampled_draft = qwen27_mtp::SampledDraft{std::move(drafted.q_probs), next_draft, params_next.abs_pos};
    result.draft = next_draft;
}


Array flash_mtp_draft_readout(const Model& model, const Array& mixed, flash_mtp::DraftTier tier,
                              std::optional<Array>* predicted_input = nullptr) {
    const auto& w = model.weights;
    const auto& layout = *model.flash_mtp;
    if (layout.shortlist && !flash_mtp::full_vocab_draft() && !w.has_fast(head_name)) {
        const auto head = flash_mtp::shortlist_head(w, head_name);
        // Keep the stock route if MLX would cast the affine metadata.
        if (mixed.dtype() == head.scales.dtype()) {
            if (tier != flash_mtp::DraftTier::full) {
                if (predicted_input) *predicted_input = mixed;
                const int end = tier == flash_mtp::DraftTier::a ? flash_mtp::shortlist_a : flash_mtp::shortlist_b;
                return flash_mtp::shortlist_argmax(
                    flash_mtp::shortlist_logits(mixed, head, 0, end, &w, false),
                    flash_mtp::shortlist_logits(mixed, head, flash_mtp::shortlist_tail,
                                                flash_mtp::shortlist_vocab, &w, false));
            }
        }
    }
    auto scores = layout.draft_head
        ? flash_mtp::project_draft_head(*layout.draft_head, mixed, false, w.pair_exact_four)
        : w.linear(mixed, head_name);
    if (layout.draft_head) ++flash_mtp::draft_head_calls;
    return mx::astype(mx::argmax(mx::reshape(scores, {-1}), 0), mx::uint32);
}

// Flash MTP head step: fold all pairs but the last into the head cache, run the full
// head layer on the last pair and return the lazy draft token (uint32 scalar).
Array flash_mtp_draft_token(const Model& model, flash_mtp::State& head, const Array& hidden,
                            const Array& tokens, flash_mtp::DraftTier tier,
                            std::optional<Array>* predicted_input = nullptr) {
    if (!head.valid) {
        throw std::logic_error("Flash MTP head timeline is invalid");
    }
    const auto& w = model.weights;
    const auto& layout = *model.flash_mtp;
    const int count = hidden.shape(0);
    auto fused = flash_mtp::fuse(w, layout, embedding_name, hidden, tokens, true);
    const auto attn_hc = layout.layer + ".attn_hyper_connection";
    if (count > 1) {
        auto history = flash_mtp::rows(fused, 0, count - 1);
        auto mixed = hc_mix(w, attn_hc, hc_norm(history, w.get(attn_hc + ".hc_norm.weight")));
        flash_mtp::append_cache(w, layout, model.rotary, head,
                                flash_mtp::cache_inputs(w, layout, mixed), 0, count - 1);
    }
    const int32_t p = head.offset();
    const int32_t position_row[] = {p, p, p};
    const Array position(position_row, {1, 3}, mx::int32);
    auto x = flash_mtp::rows(fused, count - 1, count);
    // The head layer's hyper connections take the trunk decode's fused HC-v2 kernels
    // (norm, down, up and mix in two dispatches; the attention write folds into the MLP
    // projection). hc_layer falls back to the stock blocks for any unsupported layout.
    const bool hc_v2 = flash_hc_v2::enabled(model.scoped_batch_defaults);
    x = hc_layer(w, layout.layer, x, [&](const Array& mixed) {
        // One decode row: the singleton selector (up to 262K tokens) and the FP32 index mirror apply.
        return attention(w, layout.layer, false, mixed, position, head.attention, model.rotary, true);
    }, [&](const Array& mixed) {
        return moe(model, layout.layer + ".mlp", mixed, &head.decode_moe, false, layout.top_k);
    }, hc_v2, false, false);
    const auto readout = hc_v2 ? flash_hc_v2::project(w, layout.mixer, x, false) : std::nullopt;
    auto mixed = readout ? readout->mixed
                         : hc_mix(w, layout.mixer, hc_norm(x, w.get(layout.mixer + ".hc_norm.weight")));
    auto draft = flash_mtp_draft_readout(model, mixed, tier, predicted_input);
    ++head.stats.draft_rows;
    ++head.stats.drafts;
    ++flash_mtp::totals.draft_rows;
    ++flash_mtp::totals.drafts;
    return draft;
}

// The K/V and index buffers that a Flash draft appends to. The append copies a whole buffer that an
// earlier command still holds, 2 GiB for K/V at 1M rows. Watch the buffers before the draft graph is
// built and wait after, when that command has usually finished.
struct FlashHeadBuffers {
    std::vector<std::weak_ptr<Array::Data>> held;

    void watch(const AttentionCache& cache) {
        for (const auto* bank : {&cache.keys, &cache.values, &cache.index_keys, &cache.index_keys_f32}) {
            if (*bank) held.push_back((*bank)->data_shared_ptr());
        }
    }

    void wait() const {
        if (std::any_of(held.begin(), held.end(), [](const auto& data) { return data.use_count() > 1; })) {
            mx::synchronize();
        }
    }
};

// Head drafts for W lanes in one head-layer pass: per lane the fused input and the history
// fold match `flash_mtp_draft_token` bit for bit, the last row of every lane shares batched
// attention projections, router and fused MoE, and one W-row output head (using DraftShortlist
// when active). Returns [W] uint32.
Array flash_mtp_draft_mixed(const Model& model, std::span<flash_mtp::State* const> heads,
                            std::span<const Array> hidden, std::span<const Array> tokens) {
    const auto& w = model.weights;
    const auto& layout = *model.flash_mtp;
    const int width = static_cast<int>(heads.size());
    for (int n = 0; n < width; ++n) {
        if (!heads[n]->valid) {
            throw std::logic_error("Flash MTP head timeline is invalid");
        }
    }
    FlashHeadBuffers buffers;
    for (const auto* head : heads) buffers.watch(head->attention);
    const auto attn_hc = layout.layer + ".attn_hyper_connection";
    auto fused_lanes = flash_mtp::fuse_batch(w, layout, embedding_name, hidden, tokens);
    std::vector<Array> history_rows;
    std::vector<std::tuple<int, int, int>> history_spans;
    std::vector<Array> last_rows;
    last_rows.reserve(width);
    int history_offset = 0;
    for (int n = 0; n < width; ++n) {
        const int count = hidden[n].shape(0);
        if (count > 1) {
            history_rows.push_back(flash_mtp::rows(fused_lanes[n], 0, count - 1));
            history_spans.emplace_back(n, history_offset, count - 1);
            history_offset += count - 1;
        }
        last_rows.push_back(flash_mtp::rows(fused_lanes[n], count - 1, count));
    }
    if (!history_rows.empty()) {
        auto all_history = history_rows.size() == 1 ? std::move(history_rows[0])
                                                    : mx::concatenate(std::move(history_rows), 0);
        const bool exact_history = history_offset > 1;
        auto all_mixed = hc_mix(w, attn_hc, hc_norm(all_history, w.get(attn_hc + ".hc_norm.weight")),
                                exact_history);
        const auto inputs = flash_mtp::cache_inputs(w, layout, all_mixed, exact_history);
        for (const auto& [lane, offset, rows] : history_spans) {
            flash_mtp::append_cache(w, layout, model.rotary, *heads[lane], inputs, offset, rows);
        }
    }
    std::vector<flash_batch_attention::Lane> attn_lanes;
    attn_lanes.reserve(width);
    for (int n = 0; n < width; ++n) {
        attn_lanes.push_back({&heads[n]->attention, nullptr, heads[n]->offset()});
    }
    auto x = last_rows.size() == 1 ? std::move(last_rows[0]) : mx::concatenate(std::move(last_rows), 0);
    const bool hc_v2 = flash_hc_v2::enabled(model.scoped_batch_defaults);
    auto& expert_plan = heads[0]->decode_moe;
    x = hc_layer(w, layout.layer, x, [&](const Array& mixed) {
        return flash_batch_attention::project(w, layout.layer, false, mixed, attn_lanes, model.rotary, true);
    }, [&](const Array& mixed) {
        return moe(model, layout.layer + ".mlp", mixed, &expert_plan, true, layout.top_k);
    }, hc_v2, true, true);
    const auto readout = hc_v2 ? flash_hc_v2::project(w, layout.mixer, x, false) : std::nullopt;
    auto mixed = readout ? readout->mixed
                         : hc_mix(w, layout.mixer, hc_norm(x, w.get(layout.mixer + ".hc_norm.weight")), true);
    buffers.wait();

    for (int n = 0; n < width; ++n) {
        ++heads[n]->stats.draft_rows;
        ++heads[n]->stats.drafts;
        ++flash_mtp::totals.draft_rows;
        ++flash_mtp::totals.drafts;
    }
    return mixed;
}

Array flash_mtp_draft_scores_batch(const Model& model, std::span<flash_mtp::State* const> heads,
                                   std::span<const Array> hidden, std::span<const Array> tokens) {
    const auto& w = model.weights;
    const auto& layout = *model.flash_mtp;
    auto mixed = flash_mtp_draft_mixed(model, heads, hidden, tokens);
    auto scores = layout.draft_head
        ? flash_mtp::project_draft_head(*layout.draft_head, mixed, true, w.pair_exact_four)
        : w.linear(mixed, head_name, true);
    if (layout.draft_head) {
        flash_mtp::draft_head_calls += static_cast<uint64_t>(heads.size());
    }
    return scores;
}

Array flash_mtp_draft_tokens(const Model& model, std::span<flash_mtp::State* const> heads,
                             std::span<const Array> hidden, std::span<const Array> tokens,
                             std::span<const flash_mtp::DraftTier> tiers = {}) {
    const auto& w = model.weights;
    const auto& layout = *model.flash_mtp;
    const int width = static_cast<int>(heads.size());
    auto mixed = flash_mtp_draft_mixed(model, heads, hidden, tokens);

    const bool use_shortlist = layout.shortlist && !flash_mtp::full_vocab_draft() &&
                               !w.has_fast(head_name);
    auto min_tier = flash_mtp::DraftTier::full;
    auto max_tier = flash_mtp::DraftTier::a;
    for (int n = 0; n < width; ++n) {
        const auto tier = n < static_cast<int>(tiers.size()) ? tiers[n] : flash_mtp::DraftTier::full;
        if (tier < min_tier) min_tier = tier;
        if (tier > max_tier) max_tier = tier;
    }
    if (use_shortlist && max_tier != flash_mtp::DraftTier::full) {
        const auto head = flash_mtp::shortlist_head(w, head_name);
        if (mixed.dtype() == head.scales.dtype()) {
            const int max_end = max_tier == flash_mtp::DraftTier::a ? flash_mtp::shortlist_a
                                                                    : flash_mtp::shortlist_b;
            auto prefix = flash_mtp::shortlist_logits(mixed, head, 0, max_end, &w, true);
            auto tail = flash_mtp::shortlist_logits(mixed, head, flash_mtp::shortlist_tail,
                                                    flash_mtp::shortlist_vocab, &w, true);
            if (min_tier == max_tier) {
                return flash_mtp::shortlist_argmax_rows(prefix, tail);
            }
            std::vector<Array> ids;
            ids.reserve(width);
            for (int n = 0; n < width; ++n) {
                const int end = tiers[n] == flash_mtp::DraftTier::a ? flash_mtp::shortlist_a
                                                                    : flash_mtp::shortlist_b;
                ids.push_back(flash_mtp::shortlist_argmax_rows(
                    mx::slice(prefix, {n, 0}, {n + 1, end}),
                    mx::slice(tail, {n, 0}, {n + 1, tail.shape(1)})));
            }
            return mx::concatenate(std::move(ids), 0);
        }
    }
    auto scores = w.linear(mixed, head_name, true);
    if (use_shortlist && min_tier != flash_mtp::DraftTier::full) {
        const auto head = flash_mtp::shortlist_head(w, head_name);
        if (mixed.dtype() == head.scales.dtype()) {
            std::vector<Array> ids;
            ids.reserve(width);
            for (int n = 0; n < width; ++n) {
                const auto tier = n < static_cast<int>(tiers.size()) ? tiers[n] : flash_mtp::DraftTier::full;
                if (tier == flash_mtp::DraftTier::full) {
                    ids.push_back(mx::astype(
                        mx::argmax(mx::slice(scores, {n, 0}, {n + 1, scores.shape(1)}), 1), mx::uint32));
                } else {
                    const int end = tier == flash_mtp::DraftTier::a ? flash_mtp::shortlist_a
                                                                    : flash_mtp::shortlist_b;
                    ids.push_back(flash_mtp::shortlist_argmax_rows(
                        mx::slice(scores, {n, 0}, {n + 1, end}),
                        mx::slice(scores, {n, flash_mtp::shortlist_tail},
                                  {n + 1, flash_mtp::shortlist_vocab})));
                }
            }
            return mx::concatenate(std::move(ids), 0);
        }
    }
    return mx::astype(mx::argmax(scores, 1), mx::uint32);
}

uint32_t flash_mtp_draft(Session& session, uint32_t token) {
    const auto& model = session.model;
    if (!session.flash_mtp || !session.flash_mtp->valid || !session.flash_mtp->pending ||
        session.flash_mtp->consumed) {
        throw std::logic_error("Flash MTP draft needs an undrafted trunk row");
    }
    if (token >= static_cast<uint32_t>(vocabulary)) {
        throw std::invalid_argument("MTP draft token exceeds the vocabulary");
    }
    auto& head = *session.flash_mtp;
    auto shortlist = head.shortlist;
    if (model.flash_mtp->shortlist) shortlist.commit({&token, 1}, head.pending_position + 1);
    FlashHeadBuffers buffers;
    buffers.watch(head.attention);
    auto draft = flash_mtp_draft_token(model, head, *head.pending, Array(&token, {1}, mx::uint32), shortlist.tier());
    head.consumed = true;
    std::vector<Array> roots{draft};
    flash_mtp::retain(roots, head);
    buffers.wait();
    const bool early_ple = ple_detail::early_prefetch_enabled() && !session.stops(token);
    if (early_ple) {
        vf::async_eval(roots);
        for (size_t i = 0; i < model.layers.size(); ++i) {
            if (model.layers[i].has_ple && session.layers[i].ple.hash_tables) {
                if (const auto& src = model.ple_source(i); src && src.prefetch) {
                    ple_detail::prefetch(model.weights, model.layers[i].prefix, {&token, 1},
                                         model.eos, session.layers[i].ple, src);
                }
            }
        }
    }
    mx::eval(std::move(roots));
    const uint32_t draft_id = draft.item<uint32_t>();
    head.shortlist = shortlist;
    if (early_ple) {
        for (size_t i = 0; i < model.layers.size(); ++i) {
            if (model.layers[i].has_ple && session.layers[i].ple.hash_tables) {
                if (const auto& src = model.ple_source(i); src && src.prefetch) {
                    const std::array<uint32_t, 2> draft_hist{
                        session.layers[i].ple.token_history[1],
                        token,
                    };
                    ple_detail::prefetch_at(model.weights, model.layers[i].prefix, {&draft_id, 1},
                                            model.eos, session.layers[i].ple, src, draft_hist);
                }
            }
        }
    }
    return draft_id;
}

Array flash_mtp_draft_scores(const Model& model, flash_mtp::State& head, const Array& hidden,
                             const Array& tokens) {
    if (!head.valid) {
        throw std::logic_error("Flash MTP head timeline is invalid");
    }
    const auto& w = model.weights;
    const auto& layout = *model.flash_mtp;
    const int count = hidden.shape(0);
    auto fused = flash_mtp::fuse(w, layout, embedding_name, hidden, tokens, true);
    const auto attn_hc = layout.layer + ".attn_hyper_connection";
    if (count > 1) {
        auto history = flash_mtp::rows(fused, 0, count - 1);
        auto mixed = hc_mix(w, attn_hc, hc_norm(history, w.get(attn_hc + ".hc_norm.weight")));
        flash_mtp::append_cache(w, layout, model.rotary, head,
                                flash_mtp::cache_inputs(w, layout, mixed), 0, count - 1);
    }
    const int32_t p = head.offset();
    const int32_t position_row[] = {p, p, p};
    const Array position(position_row, {1, 3}, mx::int32);
    auto x = flash_mtp::rows(fused, count - 1, count);
    const bool hc_v2 = flash_hc_v2::enabled(model.scoped_batch_defaults);
    x = hc_layer(w, layout.layer, x, [&](const Array& mixed) {
        return attention(w, layout.layer, false, mixed, position, head.attention, model.rotary, true);
    }, [&](const Array& mixed) {
        return moe(model, layout.layer + ".mlp", mixed, &head.decode_moe, false, layout.top_k);
    }, hc_v2, false, false);
    const auto readout = hc_v2 ? flash_hc_v2::project(w, layout.mixer, x, false) : std::nullopt;
    auto mixed = readout ? readout->mixed
                         : hc_mix(w, layout.mixer, hc_norm(x, w.get(layout.mixer + ".hc_norm.weight")));
    auto scores = layout.draft_head
        ? flash_mtp::project_draft_head(*layout.draft_head, mixed, false, w.pair_exact_four)
        : w.linear(mixed, head_name);
    if (layout.draft_head) ++flash_mtp::draft_head_calls;
    ++head.stats.draft_rows;
    ++head.stats.drafts;
    ++flash_mtp::totals.draft_rows;
    ++flash_mtp::totals.drafts;
    return scores;
}

uint32_t flash_mtp_draft_sampled(Session& session, uint32_t token, const sampling::Params& sample,
                                 std::span<const uint32_t> mask_words,
                                 std::span<const uint32_t> seen_words) {
    const auto& model = session.model;
    if (model.dense_27b || model.glm || !model.flash_mtp || mx::default_device() != mx::Device::gpu) {
        throw std::invalid_argument("sampled Flash MTP draft requires Flash-Next or Qwen4 on GPU");
    }
    if (!session.flash_mtp || !session.flash_mtp->valid || !session.flash_mtp->pending ||
        session.flash_mtp->consumed) {
        throw std::logic_error("Flash MTP draft needs an undrafted trunk row");
    }
    if (!std::isfinite(sample.temperature) || !(sample.temperature > 0.0f)) {
        throw std::invalid_argument("sampled MTP draft requires finite positive temperature");
    }
    if (token >= static_cast<uint32_t>(vocabulary)) {
        throw std::invalid_argument("MTP draft token exceeds the vocabulary");
    }
    auto& head = *session.flash_mtp;
    const auto head_before = transaction::capture(head.attention);
    const auto stats_before = head.stats;
    const auto totals_before = flash_mtp::totals;
    FlashHeadBuffers buffers;
    buffers.watch(head.attention);
    auto scores = flash_mtp_draft_scores(model, head, *head.pending, Array(&token, {1}, mx::uint32));
    auto drafted = sampling::sample_draft_probs(scores, sample, mask_words, seen_words);
    std::vector<Array> roots{drafted.readout, drafted.q_probs};
    flash_mtp::retain(roots, head);
    buffers.wait();
    mx::eval(std::move(roots));
    const auto* out = drafted.readout.data<uint32_t>();
    if (!out[0]) {
        transaction::restore(head.attention, head_before);
        head.stats = stats_before;
        flash_mtp::totals = totals_before;
        head.sampled_draft.reset();
        throw NonFiniteMtpLogits();
    }
    const uint32_t draft_id = out[1];
    head.consumed = true;
    head.sampled_draft = flash_mtp::SampledDraft{std::move(drafted.q_probs), draft_id, sample.abs_pos};
    return draft_id;
}

bool flash_mtp_check() {
    static const bool enabled = [] {
        const auto* value = std::getenv("VESPERFORGE_FLASH_MTP_CHECK");
        return value && std::string_view(value) == "1";
    }();
    return enabled;
}

void validate_dflash2_sampling(const sampling::Params& sample, bool has_grammar = false) {
    const uint32_t allowed_flags = (has_grammar && !(sample.temperature > 0.0f)) ? sampling::flag_mask : 0u;
    if ((sample.flags & ~allowed_flags) != 0 || !std::isfinite(sample.temperature) || sample.temperature < 0.0f ||
        !std::isfinite(sample.presence_penalty) || sample.presence_penalty != 0.0f ||
        (has_grammar && sample.temperature > 0.0f)) {
        throw std::invalid_argument("invalid or constrained DFlash2 sampling");
    }
}

uint32_t decode_dflash2_row(Session& session, uint32_t token, int32_t position,
                          const sampling::Params& sample, size_t vocab, bool rollback_nonfinite = false,
                          const GreedyGrammarOracle* grammar = nullptr) {
    const int32_t pos3[] = {position, position, position};
    const bool has_grammar = grammar != nullptr && static_cast<bool>(*grammar);
    std::vector<uint32_t> mask_words;
    sampling::Params row_sample = sample;
    if (has_grammar) {
        const size_t words = (vocab + 31u) / 32u;
        mask_words.resize(words);
        if (!grammar->fill_mask(grammar->ctx, 0, mask_words.data(), words)) {
            throw NonFiniteTextLogits();
        }
        row_sample.temperature = 0.0f;
        row_sample.flags = sampling::flag_mask;
    }
    const SampledReadout readout{row_sample, mask_words, {}};
    struct RestoreReadout {
        const SampledReadout* previous;
        ~RestoreReadout() { sampled_readout = previous; }
    } restore{sampled_readout};
    sampled_readout = (row_sample.temperature > 0.0f || has_grammar) ? &readout : nullptr;
    uint32_t next = 0;
    const auto is_nonfinite_error = [](const std::exception& e) {
        if (dynamic_cast<const NonFiniteTextLogits*>(&e) != nullptr) {
            return true;
        }
        const std::string_view msg(e.what());
        return msg.find("non-finite") != std::string_view::npos ||
               msg.find("Non-finite") != std::string_view::npos ||
               msg.find("NaN") != std::string_view::npos;
    };
    if (!session.qwen27_dflash2 ||
        (!rollback_nonfinite && !precision::current().has(precision::c_verify_nax_sdpa))) {
        if (has_grammar || rollback_nonfinite) {
            auto before = session.capture_trunk();
            try {
                forward(session, {&token, 1}, pos3, {}, {}, vocab, &next, true);
                if (has_grammar && !grammar->advance_token(grammar->ctx, 0, next)) {
                    session.restore_trunk(before);
                    throw NonFiniteTextLogits();
                }
            } catch (const std::exception& e) {
                session.restore_trunk(before);
                if (is_nonfinite_error(e)) {
                    throw NonFiniteTextLogits();
                }
                throw;
            }
            return next;
        }
        forward(session, {&token, 1}, pos3, {}, {}, vocab, &next, true);
        return next;
    }

    // Forward writes the trunk before reading logits. It flushes draft taps only after a
    // finite readout, and its unwind guard clears taps from a failed row.
    std::vector<transaction::DenseMark> before;
    before.reserve(session.layers.size());
    for (const auto& layer : session.layers) before.push_back(transaction::capture(layer.dense));
    auto& df = *session.qwen27_dflash2;
    const bool valid = df.valid;
    const auto pending_position = df.pending_position;
    const bool pending_from_copy = df.pending_from_copy;
    auto pending = std::move(df.pending_draft);
    const auto restore_qwen27 = [&] {
        for (size_t i = 0; i < before.size(); ++i) {
            transaction::restore(session.layers[i].dense, before[i]);
        }
        df.valid = valid;
        df.pending_position = pending_position;
        df.pending_from_copy = pending_from_copy;
        df.pending_draft = std::move(pending);
    };
    try {
        forward(session, {&token, 1}, pos3, {}, {}, vocab, &next, true);
    } catch (const std::exception& e) {
        restore_qwen27();
        if (is_nonfinite_error(e)) {
            throw NonFiniteTextLogits();
        }
        throw;
    }
    if (has_grammar && !grammar->advance_token(grammar->ctx, 0, next)) {
        restore_qwen27();
        throw NonFiniteTextLogits();
    }
    return next;
}

// Flash verification of R = 2 .. 8 consecutive rows `ids` at positions [p, p + R), one
// session. ids[0] is the input after the newest trunk row, ids[1] the head's draft and
// ids[2 ..] copy rows (`CopyHistory`).
//
// Exactness: every row reproduces the one-token decode. Projections, the router and
// the fused MoE take the exact-lane routes of the batch decode (`row_exact_qmv`, M=1
// QMV lanes, router GEMV, `flash_decode_moe` width R), whose rows match one-token
// arithmetic bit for bit. GDN layers advance row by row through the one-token update
// (S0 -> S1 -> ... -> SR). QSA layers append all K/V rows with one in-place slice_update
// and read each row's causal prefix through the one-token query, selector and indexed
// attention (`flash_mtp::full_attention_rows`). PLE advances its token history row by
// row. Host argmax of FP32 scores matches the plain readout.
//
// Rows commit while each verified token equals the next input and is not terminal. Row 0
// always commits. Rollback: after each row but the last, every layer records a savepoint
// mark (`transaction::capture`: integer lengths for K/V and index banks, handles for the
// recurrent state, conv and index tails, PLE history). A step that keeps `count` rows
// restores the marks after row count - 1 in O(1), which leaves the trunk exactly as
// `count` plain decodes would. No cache bytes are copied and no row is recomputed.
//
// VESPERFORGE_FLASH_MTP_CHECK=1 replays the committed rows as plain decodes from a
// savepoint and fails on the first difference (gate tooling. The replayed state is kept).
struct FlashRow0Marks {
    std::vector<std::optional<transaction::AttentionMark>> attention;
    std::vector<std::optional<transaction::PleMark>> ple;
};

struct FlashVerifyOutput {
    std::array<uint32_t, flash_mtp::max_single_verify_rows> verified{};
    int count = 1;
    Array head_rows{0.0f};
    bool early_ple = false;
    std::optional<Array> draft;
    std::optional<Array> predicted_pending;
    std::optional<Array> predicted_draft_input;
    std::optional<transaction::AttentionMark> head_before;
};

FlashVerifyOutput verify_flash_trunk_rows(
    Session& session, std::span<const uint32_t> ids, int32_t position, std::span<float> logits,
    const flash_dflash2::FlashDFlash2TapBuffer* taps = nullptr, std::vector<Array>* captured_taps = nullptr,
    flash_mtp::State* mtp_head = nullptr, const sampling::Params& sample = {},
    float* probabilities = nullptr, const GreedyGrammarOracle* grammar = nullptr,
    Array* out_scores = nullptr, int forced_commit_rows = 0, FlashRow0Marks* out_row0_marks = nullptr) {
    constexpr int max_rows = flash_mtp::max_single_verify_rows;
    const auto& model = session.model;
    if (model.dense_27b || model.glm || mx::default_device() != mx::Device::gpu) {
        throw std::invalid_argument("Flash trunk verification requires Flash-Next or Qwen4 on GPU");
    }
    const int rows = static_cast<int>(ids.size());
    // PLE gathers the rows in pairs. Copy steps keep even widths.
    if (rows < 2 || rows > max_rows || rows % 2 != 0) {
        throw std::invalid_argument("Flash trunk verification needs an even row count in 2..16");
    }
    if (forced_commit_rows < 0 || forced_commit_rows > rows) {
        throw std::invalid_argument("Flash trunk verification forced commit rows out of range");
    }
    if (forced_commit_rows > 0 && out_scores == nullptr) {
        throw std::invalid_argument("Flash trunk verification forced commit rows require out_scores");
    }
    if (std::any_of(ids.begin(), ids.end(), [](uint32_t id) { return id >= static_cast<uint32_t>(vocabulary); })) {
        throw std::invalid_argument("MTP verification token exceeds the vocabulary");
    }
    if (!logits.empty() && logits.size() != static_cast<size_t>(rows) * vocabulary) {
        throw std::invalid_argument("MTP verification logits need one vocabulary row per input");
    }
    const bool has_grammar = grammar != nullptr && static_cast<bool>(*grammar) && !(sample.temperature > 0.0f);
    if (has_grammar && (!logits.empty() || probabilities != nullptr)) {
        throw std::invalid_argument("constrained MTP verification does not support logits or probabilities readout");
    }
    if (taps && captured_taps) {
        captured_taps->assign(static_cast<size_t>(taps->num_taps), Array(0.0f));
    }
    const bool check = flash_mtp_check() && session.savepoints.depth() < transaction::max_depth;
    auto before = session.capture_trunk();

    const auto& w = model.weights;
    const bool use_fast_weights = !precision::detail::active ||
        (precision::current().effective() & precision::w_mask) != 0;
    // More than four rows always take the original weights (the hot overlay serves 1-4 rows).
    std::optional<DecodeHotWeightsScope> hot(std::in_place, w, true, rows, use_fast_weights);
    auto x = embedding(w, ids, {}, embedding_name, streams);
    if (x.dtype() != mx::bfloat16) {
        throw std::runtime_error("Flash MTP verification requires BF16 activations");
    }
    const int layers = static_cast<int>(model.layers.size());
    bool has_ple_prefetch = false;
    for (int i = 0; i < layers; ++i) {
        if (model.layers[i].has_ple) {
            if (const auto& src = model.ple_source(static_cast<size_t>(i)); src && src.prefetch) {
                has_ple_prefetch = true;
                ple_detail::prefetch(w, model.layers[i].prefix, ids, model.eos, session.layers[i].ple, src);
            }
        }
    }
    std::array<int32_t, 3 * max_rows> position_rows{};
    for (int r = 0; r < rows; ++r) {
        std::fill_n(position_rows.begin() + 3 * r, 3, position + r);
    }
    const Array positions(position_rows.data(), {rows, 3}, mx::int32);
    const auto* moe_setting = std::getenv("VESPERFORGE_FLASH_DECODE_MOE");
    const bool fuse_moe = !moe_setting || std::string_view(moe_setting) == "1";
    const bool hc_v2 = flash_hc_v2::enabled(model.scoped_batch_defaults);
    const bool hc_cross = hc_v2 && flash_hc_v2::cross_write_enabled(model.scoped_batch_defaults);
    const auto* eager_setting = std::getenv("VESPERFORGE_FLASH_DECODE_ASYNC");
    const bool eager = !eager_setting || std::string_view(eager_setting) == "1";
    const int eager_stride = eager ? flash_decode_eval::eager_stride_from_env(rows) : 0;
    const bool early_ple = has_ple_prefetch && ple_detail::early_prefetch_enabled();
    HcResidual hc_residual;
    flash_decode_eval::Pending pending(layers, false);
    // Marks after row r (r < rows - 1) of layer i at i * (rows - 1) + r.
    const int marks = rows - 1;
    std::vector<std::optional<transaction::AttentionMark>> after_row(layers * marks);
    std::vector<std::optional<transaction::PleMark>> ple_after_row(layers * marks);

    for (int i = 0; i < layers; ++i) {
        const auto& layer = model.layers[i];
        const auto& prefix = layer.prefix;
        auto& state = session.layers[i];
        if (layer.has_ple) {
            flush_hc_residual(x, hc_residual);
            // Row r hashes the history that row r - 1 leaves.
            const auto ple_prefix = prefix + ".ple.";
            const auto embedding_prefix = ple_prefix + "ple_embedding";
            const auto& ple_src = model.ple_source(static_cast<size_t>(i));
            ple_detail::ensure_hash_tables(w, embedding_prefix, model.eos, state.ple, ple_src);
            const auto history = state.ple.token_history;
            const bool pack = ple_src || ple_detail::can_pack_pair(w, embedding_prefix, state.ple);
            std::array<std::array<uint32_t, 2>, max_rows> histories{};
            std::vector<Array> parts;
            for (int r = 0; r < rows; r += 2) {
                if (pack) {
                    // Two tokens in one gather/pack and one dequantize (elementwise, so each
                    // row equals its one-token gather).
                    auto both = ple_detail::prepare(w, ple_prefix, ids.subspan(r, 2), model.eos, state.ple,
                                                    ple_src, true);
                    histories[r] = {state.ple.token_history[1], ids[r]};
                    histories[r + 1] = both.token_history;
                    state.ple.token_history = both.token_history;
                    parts.push_back(std::move(both.embedded));
                    ++ple_pair_gathers;
                } else {
                    for (int j = r; j < r + 2; ++j) {
                        auto step = ple_detail::prepare(w, ple_prefix, ids.subspan(j, 1), model.eos, state.ple,
                                                        ple_src, true);
                        histories[j] = step.token_history;
                        state.ple.token_history = step.token_history;
                        parts.push_back(std::move(step.embedded));
                    }
                }
            }
            state.ple.token_history = history;
            const auto embedded = parts.size() == 1 ? parts.front() : mx::concatenate(parts, 0);
            const auto keys = w.linear(embedded, ple_prefix + "key_proj", true);
            const auto values = w.linear(embedded, ple_prefix + "value_proj", true);
            using attention_detail::projection_row;
            std::vector<Array> outputs;
            for (int r = 0; r < rows; ++r) {
                outputs.push_back(ple_detail::apply(w, ple_prefix, projection_row(x, r), projection_row(keys, r),
                                                    projection_row(values, r), state.ple, histories[r]));
                if (r + 1 < rows) {
                    ple_after_row[i * marks + r] = transaction::capture(state.ple);
                }
            }
            x = x + mx::concatenate(outputs, 0);
        }
        const auto capture_tap = [&](dflash2::TapAdapter source, const Array& input) {
            if (!taps || !captured_taps) return;
            if (const auto slot = taps->slot_for(i, source)) {
                auto& tap = (*captured_taps)[static_cast<size_t>(*slot)];
                tap = taps->feature(input);
#ifdef VESPERFORGE_TEST_FLASH_HC_TAPS
                trace_flash_hc_feature(session, i, position, source, tap);
#endif
                pending.keep(std::optional<Array>{tap});
            }
        };
        const auto attn = [&](const Array& mixed) {
#ifdef VESPERFORGE_TEST_FLASH_HC_TAPS
            trace_flash_hc_tap(session, i, position, dflash2::TapAdapter::NextLayerHcAttnMixed, mixed);
#endif
            capture_tap(dflash2::TapAdapter::NextLayerHcAttnMixed, mixed);
            if (layer.linear) {
                const auto name = prefix + ".linear_attn";
                const auto projected = attention_detail::delta_inputs(w, name, mixed, true);
                const bool fused = gdn::decode_enabled();
                AttentionCache* const cache = &state.attention;
                if (auto all = attention_detail::delta_state_rows(
                        w, name, projected, {&cache, 1}, rows,
                        attention_detail::DeltaVariant::FlashNext, fused,
                        [&](int, int r, const AttentionCache& row) {
                            after_row[i * marks + r] = transaction::capture(row);
                        })) {
                    return w.linear(*all, name + ".out_proj", true);
                }
                std::vector<Array> outputs;
                for (int r = 0; r < rows; ++r) {
                    outputs.push_back(attention_detail::delta_state(
                        w, name, projected.lane(r), state.attention,
                        attention_detail::DeltaVariant::FlashNext, fused));
                    if (r + 1 < rows) {
                        after_row[i * marks + r] = transaction::capture(state.attention);
                    }
                }
                return w.linear(mx::concatenate(outputs, 0), name + ".out_proj", true);
            }
            const auto name = prefix + ".self_attn";
            auto out = flash_mtp::full_attention_rows(
                w, name, attention_detail::full_inputs(w, name, mixed, true), positions,
                state.attention, model.rotary, attention_detail::flash_kv_reuse_enabled(),
                [&](int r, const AttentionCache& cache) { after_row[i * marks + r] = transaction::capture(cache); });
            return w.linear(out, name + ".o_proj", true);
        };
        const auto mlp = [&](const Array& mixed) {
            return moe(model, prefix + ".mlp", mixed, fuse_moe ? &state.decode_moe : nullptr, true);
        };
        x = hc_layer(w, prefix, x, attn, mlp, hc_v2, true, true, hc_cross ? &hc_residual : nullptr);
#ifdef VESPERFORGE_TEST_FLASH_HC_TAPS
        trace_flash_hc_tap(session, i, position, dflash2::TapAdapter::PostLayerHcMean4, x, hc_residual);
#endif
        if (taps && captured_taps && taps->slot_for(i, dflash2::TapAdapter::PostLayerHcMean4)) {
            auto completed = hc_residual ? hc_write(x, hc_residual->first, hc_residual->second) : x;
            capture_tap(dflash2::TapAdapter::PostLayerHcMean4, completed);
        }
        keep_cache_roots(pending, state);
        if (eager && flash_decode_eval::eager_boundary(i, layers, eager_stride)) {
            if (hc_residual) {
                vf::async_eval(x, hc_residual->first, hc_residual->second);
            } else {
                vf::async_eval(x);
            }
        }
    }

    FlashVerifyOutput out;
    out.early_ple = early_ple;
    // The head reads the residual streams with the last MLP write applied.
    if (mtp_head != nullptr) {
        out.head_rows = hc_residual ? hc_write(x, hc_residual->first, hc_residual->second) : x;
    }
    auto fused_readout = [&]() -> std::optional<flash_hc_v2::Result> {
        if (!hc_v2) {
            return std::nullopt;
        }
        if (!hc_residual) {
            return flash_hc_v2::project(w, mixer_name, x, false);
        }
        const flash_hc_v2::ResidualWrite write{hc_residual->first, hc_residual->second};
        auto output = flash_hc_v2::project(w, mixer_name, x, false, &write);
        if (output) {
            ++hc_cross_writes;
        } else {
            flush_hc_residual(x, hc_residual);
        }
        return output;
    }();
    auto mixed = fused_readout ? fused_readout->mixed
        : hc_mix(w, mixer_name, hc_norm(x, w.get(std::string(mixer_name) + ".hc_norm.weight")), true);
    auto scores = w.linear(mixed, head_name, true);
    if (scores.shape() != mx::Shape{rows, vocabulary}) {
        throw std::runtime_error("invalid Flash MTP verification logits shape");
    }
    if (out_scores != nullptr) {
        if (mtp_head != nullptr) {
            pending.eval(scores, out.head_rows);
        } else {
            pending.eval(scores);
        }
        hot.reset();
        *out_scores = scores;
        if (out_row0_marks != nullptr && rows == 2) {
            out_row0_marks->attention.resize(static_cast<size_t>(layers));
            out_row0_marks->ple.resize(static_cast<size_t>(layers));
            for (int i = 0; i < layers; ++i) {
                out_row0_marks->attention[i] = after_row[i * marks];
                out_row0_marks->ple[i] = ple_after_row[i * marks];
            }
        }
        if (forced_commit_rows == 0) {
            session.restore_trunk(before);
        } else if (forced_commit_rows < rows) {
            for (int i = 0; i < layers; ++i) {
                if (const auto& mark = after_row[i * marks + forced_commit_rows - 1]) {
                    transaction::restore(session.layers[i].attention, *mark);
                }
                if (const auto& mark = ple_after_row[i * marks + forced_commit_rows - 1]) {
                    transaction::restore(session.layers[i].ple, *mark);
                }
            }
        }
        before.layers.clear();
        after_row.clear();
        ple_after_row.clear();
        out.count = forced_commit_rows;
        return out;
    }
    const auto stats_before = mtp_head ? mtp_head->stats : flash_mtp::Stats{};
    const auto totals_before = flash_mtp::totals;
    const auto restore_head = [&] {
        if (mtp_head && out.head_before) {
            transaction::restore(mtp_head->attention, *out.head_before);
            mtp_head->stats = stats_before;
            flash_mtp::totals = totals_before;
        }
    };
    const auto launch_ple_stage1 = [&](uint32_t next_tok0, int kept_rows) {
        if (!early_ple || check || session.stops(next_tok0)) {
            return;
        }
        for (int i = 0; i < layers; ++i) {
            if (model.layers[i].has_ple) {
                if (const auto& src = model.ple_source(static_cast<size_t>(i)); src && src.prefetch) {
                    const auto post_history =
                        (kept_rows < rows && ple_after_row[i * marks + kept_rows - 1])
                            ? ple_after_row[i * marks + kept_rows - 1]->token_history
                            : session.layers[i].ple.token_history;
                    ple_detail::prefetch_at(w, model.layers[i].prefix, {&next_tok0, 1},
                                            model.eos, session.layers[i].ple, src, post_history);
                }
            }
        }
    };
    bool readout_parsed = false;
    int count = 1;
    std::array<std::vector<uint32_t>, max_rows> check_masks;
    if (has_grammar || sample.temperature > 0.0f || (logits.empty() && (probabilities || !host_verify_readout()))) {
        auto readout = [&] {
            if (!(sample.temperature > 0.0f)) return mtp_readout(scores, probabilities != nullptr);
            std::array<sampling::Params, max_rows> params;
            for (int r = 0; r < rows; ++r) {
                params[r] = sample;
                params[r].abs_pos += static_cast<uint64_t>(r);
            }
            return sampling::sample_readout(scores, {params.data(), static_cast<size_t>(rows)}, {});
        }();
        const int stride = readout.shape(1);
        const auto read_row = [&](const uint32_t* words, int row) {
            const auto* result = words + stride * row;
            if (stride == 3) {
                probabilities[row] = std::bit_cast<float>(result[2]);
            }
            out.verified[row] = result[1];
            return result[0] != 0;
        };
        // Set VESPERFORGE_MTP_SPEC_DRAFT=0 or =1 to override the default. Narrow Flash-Next
        // models (hidden size <= 2048) enable speculative drafting by default. Wider heads pay
        // more to re-draft on rejections than the removed host synchronization saves.
        // VESPERFORGE_MTP_SPEC_WIDE=0 limits prediction to the draft pair.
        const auto* spec_draft = std::getenv("VESPERFORGE_MTP_SPEC_DRAFT");
        const bool use_spec_draft = !has_grammar && mtp_head != nullptr && (spec_draft
            ? std::string_view(spec_draft) != "0"
            : model.flash_geom.hidden_size <= 2048);
        const auto* spec_wide = rows > 2 ? std::getenv("VESPERFORGE_MTP_SPEC_WIDE") : nullptr;
        if (use_spec_draft && (!spec_wide || std::string_view(spec_wide) != "0") && !session.stops(ids[1])) {
            // The trunk graph already owns its weights. The head uses the base weights.
            hot.reset();
            out.head_before = transaction::capture(mtp_head->attention);
            try {
                const auto next_token = mx::reshape(mx::slice(readout, {rows - 1, 1}, {rows, 2}), {1});
                const auto next_ids = mx::concatenate({Array(ids.data() + 1, {rows - 1}, mx::uint32), next_token});
                out.predicted_pending = flash_mtp::own_row(out.head_rows, rows - 1);
                out.draft = flash_mtp_draft_token(model, *mtp_head, out.head_rows, next_ids,
                                                 mtp_head->shortlist.tier(), &out.predicted_draft_input);
                std::vector<Array> roots;
                flash_mtp::retain(roots, *mtp_head);
                for (const auto& root : roots) {
                    pending.keep(root);
                }
                if (early_ple) {
                    // Submit trunk readout and speculative draft asynchronously so the GPU never
                    // stalls, then wake as soon as readout completes to start Stage 1 PLE I/O.
                    vf::async_eval(readout);
                    auto [submitted, cache_arrays] = pending.take(out.head_rows, *out.draft, *out.predicted_pending);
                    vf::async_eval(submitted);
                    mx::eval(readout);
                    const auto* words = readout.data<uint32_t>();
                    for (int r = 0; r < rows; ++r) {
                        if (!read_row(words, r)) {
                            pending.finish(submitted, cache_arrays);
                            throw NonFiniteMtpLogits();
                        }
                    }
                    count = 1;
                    while (count < rows && out.verified[count - 1] == ids[count] &&
                           !session.stops(out.verified[count - 1])) {
                        ++count;
                    }
                    readout_parsed = true;
                    launch_ple_stage1(out.verified[count - 1], count);
                    pending.finish(submitted, cache_arrays);
                } else {
                    pending.eval(readout, out.head_rows, *out.draft, *out.predicted_pending);
                }
            } catch (...) {
                mx::synchronize();
                session.restore_trunk(before);
                restore_head();
                throw;
            }
        } else {
            if (has_grammar && mtp_head != nullptr) {
                pending.eval(readout, scores, out.head_rows);
            } else if (has_grammar) {
                pending.eval(readout, scores);
            } else if (mtp_head != nullptr) {
                pending.eval(readout, out.head_rows);
            } else {
                pending.eval(readout);
            }
            hot.reset();
        }
        ++verify_device_readouts;
        if (has_grammar) {
            const auto* words = readout.data<uint32_t>();
            std::vector<uint32_t> mask_scratch;
            const size_t mask_word_count = (static_cast<size_t>(vocabulary) + 31u) / 32u;
            count = 0;
            for (int r = 0; r < rows; ++r) {
                const auto* row_res = words + stride * r;
                if (check) {
                    check_masks[r].resize(mask_word_count);
                    if (!grammar->fill_mask(grammar->ctx, r, check_masks[r].data(), mask_word_count)) {
                        session.restore_trunk(before);
                        restore_head();
                        throw NonFiniteMtpLogits();
                    }
                }
                const auto resolved = resolve_greedy_constrained_row(
                    scores, 0, r, row_res[0] != 0u, row_res[1], *grammar, mask_scratch, masked_greedy_row);
                if (!resolved.ok) {
                    session.restore_trunk(before);
                    restore_head();
                    throw NonFiniteMtpLogits();
                }
                out.verified[r] = resolved.token;
                count = r + 1;
                if (session.stops(resolved.token) || r + 1 >= rows || resolved.token != ids[r + 1]) {
                    break;
                }
            }
            readout_parsed = true;
            launch_ple_stage1(out.verified[count - 1], count);
        } else if (!readout_parsed) {
            const auto* words = readout.data<uint32_t>();
            for (int r = 0; r < rows; ++r) {
                if (!read_row(words, r)) {
                    session.restore_trunk(before);
                    restore_head();
                    throw NonFiniteMtpLogits();
                }
            }
        }
    } else {
        // Host readout matches the one-token path.
        auto host_scores = mx::astype(scores, mx::float32);
        if (mtp_head != nullptr) {
            pending.eval(host_scores, out.head_rows);
        } else {
            pending.eval(host_scores);
        }
        hot.reset();
        const float* row_scores = host_scores.data<float>();
        if (!std::all_of(row_scores, row_scores + rows * vocabulary, [](float v) { return std::isfinite(v); })) {
            session.restore_trunk(before);
            throw NonFiniteMtpLogits();
        }
        if (!logits.empty()) {
            std::copy_n(row_scores, logits.size(), logits.data());
        }
        for (int r = 0; r < rows; ++r) {
            out.verified[r] = host_argmax(row_scores + r * vocabulary, vocabulary);
        }
    }
    // Row k + 1 holds while row k verified its input and that token does not end the request.
    if (!readout_parsed) {
        count = 1;
        while (count < rows && out.verified[count - 1] == ids[count] && !session.stops(out.verified[count - 1])) {
            ++count;
        }
        launch_ple_stage1(out.verified[count - 1], count);
    }
    if (count < rows && out.draft) {
        restore_head();
        out.head_before.reset();
        out.draft.reset();
        out.predicted_draft_input.reset();
    }

    if (check) {
        // Replay the committed rows as plain one-token decodes from the same state.
        session.restore_trunk(before);
        session.fold_suppressed = true;
        std::array<uint32_t, max_rows> replay{};
        std::vector<float> plain(vocabulary);
        try {
            for (int r = 0; r < count; ++r) {
                if (has_grammar) {
                    sampling::Params row_sample = sample;
                    row_sample.temperature = 0.0f;
                    row_sample.flags = sampling::flag_mask;
                    const SampledReadout row_readout{row_sample, check_masks[r], {}};
                    struct RestoreReadout {
                        const SampledReadout* previous;
                        ~RestoreReadout() { sampled_readout = previous; }
                    } restore{sampled_readout};
                    sampled_readout = &row_readout;
                    const int32_t row[] = {position + r, position + r, position + r};
                    forward(session, ids.subspan(r, 1), row, {}, {}, vocabulary, &replay[r], true);
                } else if (sample.temperature > 0.0f) {
                    auto row_sample = sample;
                    row_sample.abs_pos += static_cast<uint64_t>(r);
                    replay[r] = decode_dflash2_row(session, ids[r], position + r, row_sample, vocabulary);
                } else {
                    const int32_t row[] = {position + r, position + r, position + r};
                    forward(session, ids.subspan(r, 1), row, {}, plain, vocabulary, &replay[r], true);
                }
            }
        } catch (...) {
            session.fold_suppressed = false;
            session.restore_trunk(before);
            restore_head();
            throw;
        }
        session.fold_suppressed = false;
        for (int r = 0; r < count; ++r) {
            if (replay[r] != out.verified[r]) {
                session.restore_trunk(before);
                restore_head();
                char message[160];
                std::snprintf(message, sizeof(message),
                              "Flash MTP verification differs from plain decode at position %d, row %d: %u vs %u",
                              position, r, out.verified[r], replay[r]);
                throw std::runtime_error(message);
            }
        }
        ++flash_mtp::checked_steps;
    } else if (count < rows) {
        // Back to the state of `count` plain decodes: swap the handles of row count - 1 in and
        // lower the append-only lengths. The rejected rows stay beyond them unread.
        for (int i = 0; i < layers; ++i) {
            if (const auto& mark = after_row[i * marks + count - 1]) {
                transaction::restore(session.layers[i].attention, *mark);
            }
            if (const auto& mark = ple_after_row[i * marks + count - 1]) {
                transaction::restore(session.layers[i].ple, *mark);
            }
        }
    }
    before.layers.clear();
    out.head_before.reset();
    after_row.clear();
    ple_after_row.clear();
    out.count = count;
    return out;
}

void verify_flash_mtp_rows(Session& session, std::span<const uint32_t> ids, int32_t position,
                           MtpStep& result, std::span<float> logits, float* probabilities = nullptr,
                           const GreedyGrammarOracle* grammar = nullptr) {
    constexpr int max_rows = flash_mtp::max_verify_rows;
    const auto& model = session.model;
    if (model.dense_27b || model.glm || !model.flash_mtp || mx::default_device() != mx::Device::gpu) {
        throw std::invalid_argument("Flash MTP verification requires Flash-Next with its head on GPU");
    }
    if (!session.flash_mtp || !session.flash_mtp->valid || !session.flash_mtp->pending ||
        !session.flash_mtp->consumed) {
        throw std::logic_error("Flash MTP verification needs a drafted session");
    }
    auto& head = *session.flash_mtp;
    if (head.pending_position + 1 != position) {
        throw std::invalid_argument("MTP verification position does not follow the head");
    }
    if (session.flash_dflash2) {
        session.flash_dflash2->invalidate();
    }
    auto trunk = verify_flash_trunk_rows(session, ids, position, logits, nullptr, nullptr, &head, {},
                                         probabilities, grammar);
    const int count = trunk.count;
    const int rows = static_cast<int>(ids.size());

    ++head.stats.verify_steps;
    ++flash_mtp::totals.verify_steps;
    if (count > 1) {
        ++head.stats.accepted;
        ++flash_mtp::totals.accepted;
    }
    for (int k = 0; k < max_rows; ++k) {
        result.tokens[k] = trunk.verified[std::min(k, count - 1)];
    }
    result.count = static_cast<uint32_t>(count);
    auto shortlist = head.shortlist;
    if (model.flash_mtp->shortlist) {
        shortlist.commit({trunk.verified.data(), static_cast<size_t>(count)}, position + 1);
    }
    const bool draft_ready = trunk.draft.has_value();
    if (!draft_ready) {
        // The head folds every committed row with the token after it and drafts past the last.
        trunk.draft = flash_mtp_draft_token(model, head, count == rows ? trunk.head_rows : flash_mtp::rows(trunk.head_rows, 0, count),
                                            Array(trunk.verified.data(), {count}, mx::uint32), shortlist.tier());
    } else if (trunk.predicted_draft_input && shortlist.tier() > head.shortlist.tier()) {
        // The accepted head cache is valid. A wider tier needs a new draft readout.
        trunk.draft = flash_mtp_draft_readout(model, *trunk.predicted_draft_input, shortlist.tier());
    }
    head.stats.committed += result.count;
    flash_mtp::totals.committed += result.count;
    const int last = count - 1;
    head.pending = draft_ready ? std::move(*trunk.predicted_pending) : flash_mtp::own_row(trunk.head_rows, last);
    head.pending_position = position + last;
    head.consumed = true;
    if (!draft_ready) {
        std::vector<Array> roots{*trunk.draft};
        flash_mtp::retain(roots, head);
        mx::eval(std::move(roots));
    }
    result.draft = trunk.draft->item<uint32_t>();
    head.shortlist = shortlist;
    head.copy.append(ids.first(count));
    if (trunk.early_ple && !flash_mtp_check() && !session.stops(trunk.verified[count - 1])) {
        const auto& w = model.weights;
        const int layers = static_cast<int>(model.layers.size());
        for (int i = 0; i < layers; ++i) {
            if (model.layers[i].has_ple) {
                if (const auto& src = model.ple_source(static_cast<size_t>(i)); src && src.prefetch) {
                    const std::array<uint32_t, 2> draft_hist{
                        session.layers[i].ple.token_history[1],
                        trunk.verified[count - 1],
                    };
                    ple_detail::prefetch_at(w, model.layers[i].prefix, {&result.draft, 1},
                                            model.eos, session.layers[i].ple, src, draft_hist);
                }
            }
        }
    }
}

int propose_flash_dflash2_copy(Session& session, flash_dflash2::FlashDFlash2Session& df,
                               uint32_t anchor_token, int32_t position, int max_drafts) {
    if (df.sentinel.bypass || !session.history_copy || !copy_draft_enabled() || max_drafts <= 0 ||
        session.stops(anchor_token) || position < 0 ||
        anchor_token >= static_cast<uint32_t>(df.model->config.vocab_size)) {
        return 0;
    }
    const int context_cap = session.context_len > 0
        ? std::min(session.context_len, df.model->config.max_position_embeddings)
        : df.model->config.max_position_embeddings;
    const int limit = std::min({HistoryCopyDraft::kMaxDrafts, max_drafts, context_cap - position - 1});
    if (limit <= 0) {
        return 0;
    }
    std::array<int32_t, HistoryCopyDraft::kMaxDrafts> copied_tokens{};
    const int copied = session.history_copy->propose(
        anchor_token, position, limit, copied_tokens,
        [&](uint32_t next) {
            return next >= static_cast<uint32_t>(vocabulary) || session.stops(next);
        });
    if (copied <= 0) {
        return 0;
    }
    df.pending_draft.resize(static_cast<size_t>(copied));
    for (int i = 0; i < copied; ++i) {
        df.pending_draft[static_cast<size_t>(i)] = static_cast<uint32_t>(copied_tokens[static_cast<size_t>(i)]);
    }
    df.pending_position = position;
    df.pending_from_copy = true;
    return copied;
}

bool propose_flash_dflash2(Session& session, uint32_t anchor_token, int32_t position,
                          const sampling::Params& sample = {}, std::span<const Array> extra_eval = {},
                          const flash_dflash2::FlashDFlash2Sentinel* sentinel_override = nullptr) {
    if (!session.flash_dflash2 || !session.flash_dflash2->valid || !session.flash_dflash2->model) {
        return false;
    }
    auto& df = *session.flash_dflash2;
    const auto& dmodel = *df.model;
    if (session.stops(anchor_token) || position < 0 ||
        anchor_token >= static_cast<uint32_t>(dmodel.config.vocab_size)) {
        df.clear_pending();
        return false;
    }
    if (propose_flash_dflash2_copy(session, df, anchor_token, position, HistoryCopyDraft::kMaxDrafts) > 0) {
        if (!extra_eval.empty()) {
            mx::eval(std::vector<Array>(extra_eval.begin(), extra_eval.end()));
        }
        return true;
    }
    const auto& sentinel = sentinel_override ? *sentinel_override : df.sentinel;
    const int block_size = dmodel.config.block_size;
    if (!sentinel.should_use_draft() ||
        position + block_size > dmodel.config.max_position_embeddings) {
        df.clear_pending();
        return false;
    }
    std::vector<uint32_t> blk_ids(static_cast<size_t>(block_size),
                                  static_cast<uint32_t>(dmodel.config.mask_token_id));
    blk_ids[0] = anchor_token;
    Array blk_embeds = session.model.weights.embedding(
        Array(blk_ids.data(), {block_size}, mx::uint32), embedding_name);
    auto exact_ctx = precision::current();
    exact_ctx.plan = precision::exact;
    const precision::Scope exact_scope(exact_ctx);
    auto proposal = dmodel.propose_block_with_embeddings(
        df.state, anchor_token, blk_embeds,
        [&](const Array& h_prop) { return session.model.weights.linear(h_prop, head_name, true); },
        sample, position, extra_eval, /*exact_lanes=*/true);
    ++df.stats.propose_calls;
    df.pending_draft = std::move(proposal.draft_tokens);
    df.pending_position = position;
    df.pending_from_copy = false;
    return !df.pending_draft.empty();
}

void verify_flash_dflash2_step(Session& session, uint32_t tok0, int32_t position,
                              int remaining_budget, std::vector<uint32_t>& committed_out,
                              const sampling::Params& sample = {},
                              const GreedyGrammarOracle* grammar = nullptr) {
    committed_out.clear();
    if (session.model.dense_27b || session.model.glm || mx::default_device() != mx::Device::gpu) {
        throw std::invalid_argument("DFlash2 verification requires Flash-Next or Qwen4 on GPU");
    }
    if (!session.flash_dflash2 || !session.flash_dflash2->valid || !session.flash_dflash2->model) {
        throw std::logic_error("DFlash2 verification needs an active FlashDFlash2Session");
    }
    if (tok0 >= static_cast<uint32_t>(vocabulary)) {
        throw std::invalid_argument("DFlash2 verification token exceeds the vocabulary");
    }
    if (remaining_budget <= 0) {
        return;
    }
    auto& df = *session.flash_dflash2;
    const auto& dmodel = *df.model;
    df.tap_buffer.flush_to_state(dmodel, df.state);

    const bool sentinel_allowed = df.sentinel.should_use_draft();
    bool from_copy = false;
    int valid_drafts = 0;
    if (df.pending_position == position && !df.pending_draft.empty()) {
        if (df.pending_from_copy) {
            if (!df.sentinel.bypass && session.history_copy && copy_draft_enabled()) {
                from_copy = true;
            } else {
                df.clear_pending();
            }
        }
        if (from_copy || sentinel_allowed) {
            while (valid_drafts < static_cast<int>(df.pending_draft.size()) &&
                   df.pending_draft[static_cast<size_t>(valid_drafts)] < static_cast<uint32_t>(vocabulary)) {
                ++valid_drafts;
            }
        }
    }
    if (valid_drafts == 0 && remaining_budget >= 2) {
        const int copied = propose_flash_dflash2_copy(session, df, tok0, position, remaining_budget - 1);
        if (copied > 0) {
            from_copy = true;
            valid_drafts = copied;
        }
    }
    const int max_block = from_copy
        ? flash_mtp::max_single_verify_rows
        : std::min(dmodel.config.block_size, flash_mtp::max_single_verify_rows);
    const int rows = (valid_drafts > 0)
        ? flash_dflash2::clamp_even_verify_rows(std::min(max_block, valid_drafts + 1),
                                                remaining_budget, max_block)
        : 0;

    if (rows < 2) {
        const bool rollback_nonfinite = (precision::current().effective() & dflash2_nax_verify) != 0;
        const uint32_t next_tok = decode_dflash2_row(session, tok0, position, sample, vocabulary,
                                                     rollback_nonfinite, grammar);
        df.clear_pending();
        if (!sentinel_allowed) {
            ++df.stats.sentinel_disabled_steps;
        }
        committed_out.push_back(next_tok);
        ++df.stats.committed;
        if (session.history_copy) {
            session.history_copy->settle(0, 0, 0);
        }
        if (!sentinel_allowed && df.sentinel.disabled) {
            df.sentinel.observe_plain_decode(1);
        }
        if (remaining_budget > 1 && !session.stops(next_tok)) {
            auto next_sample = sample;
            next_sample.flags &= ~sampling::flag_mask;
            ++next_sample.abs_pos;
            propose_flash_dflash2(session, next_tok, position + 1, next_sample);
        }
        return;
    }

    std::array<uint32_t, flash_mtp::max_single_verify_rows> ids{};
    ids[0] = tok0;
    for (int r = 1; r < rows; ++r) {
        ids[static_cast<size_t>(r)] = df.pending_draft[static_cast<size_t>(r - 1)];
    }

    std::vector<Array> captured_taps;
    FlashVerifyOutput trunk;
    try {
        trunk = verify_flash_trunk_rows(
            session, {ids.data(), static_cast<size_t>(rows)}, position, {},
            &df.tap_buffer, &captured_taps, nullptr, sample, nullptr, grammar);
    } catch (...) {
        df.clear_pending();
        df.tap_buffer.clear();
        throw;
    }

    const int count = trunk.count;
    const int D = dmodel.config.hidden_size;
    std::vector<Array> tap_slices;
    tap_slices.reserve(captured_taps.size());
    for (const auto& t : captured_taps) {
        if (t.ndim() != 2 || t.shape(0) != rows || t.shape(1) != D) {
            throw std::runtime_error("verify_flash_dflash2_step: captured tap shape mismatch");
        }
        Array sl = (count == rows) ? t : mx::slice(t, {0, 0}, {count, D});
        if (sl.dtype() != mx::bfloat16) {
            sl = mx::astype(std::move(sl), mx::bfloat16);
        }
        tap_slices.push_back(std::move(sl));
    }
    Array tap_concat = (tap_slices.size() == 1)
        ? std::move(tap_slices[0])
        : mx::concatenate(std::move(tap_slices), -1);
    std::vector<int> tap_positions(static_cast<size_t>(count));
    for (int r = 0; r < count; ++r) {
        tap_positions[static_cast<size_t>(r)] = position + r;
    }
    std::vector<Array> deferred_eval;
    {
        auto exact_ctx = precision::current();
        exact_ctx.plan = precision::exact;
        const precision::Scope exact_scope(exact_ctx);
        dmodel.commit_context(df.state, tap_concat, tap_positions, &deferred_eval, /*exact_lanes=*/true);
    }

    auto predicted = df.sentinel;
    if (from_copy) {
        if (predicted.disabled) {
            predicted.observe_plain_decode(count);
        }
    } else {
        predicted.observe_step(count);
    }
    if (session.history_copy) {
        if (from_copy) {
            session.history_copy->settle(rows - 1, 0, count - 1);
            session.history_copy->stats.committed += static_cast<uint64_t>(count);
        } else {
            session.history_copy->settle(0, rows - 1, count - 1);
        }
        session.history_copy->append({ids.data(), static_cast<size_t>(count)});
    }
    df.clear_pending();
    const uint32_t next_anchor = trunk.verified[static_cast<size_t>(count - 1)];
    auto next_sample = sample;
    next_sample.flags &= ~sampling::flag_mask;
    next_sample.abs_pos += static_cast<uint64_t>(count);
    const bool proposed = remaining_budget - count > 1 &&
        propose_flash_dflash2(session, next_anchor, position + count, next_sample, deferred_eval,
                              &predicted);
    if (!proposed && !deferred_eval.empty()) mx::eval(std::move(deferred_eval));

    committed_out.assign(trunk.verified.begin(), trunk.verified.begin() + count);
    if (!from_copy) {
        ++df.stats.verify_steps;
        df.stats.draft_tokens += static_cast<uint64_t>(rows - 1);
        df.stats.accepted += static_cast<uint64_t>(count - 1);
        df.stats.committed += static_cast<uint64_t>(count);
    }
    df.sentinel = predicted;
}

int propose_qwen27_dflash2_copy(Session& session, Qwen27DFlash2Session& df,
                                uint32_t anchor_token, int32_t position, int max_drafts) {
    if (df.sentinel.bypass || !session.history_copy || !copy_draft_enabled() || max_drafts <= 0 ||
        session.stops(anchor_token) || position < 0 ||
        anchor_token >= static_cast<uint32_t>(df.model->config.vocab_size)) {
        return 0;
    }
    const int context_cap = session.context_len > 0
        ? std::min(session.context_len, df.model->config.max_position_embeddings)
        : df.model->config.max_position_embeddings;
    const int max_block_drafts = std::min(df.model->config.block_size, flash_mtp::max_verify_rows) - 1;
    const int limit = std::min({HistoryCopyDraft::kMaxDrafts, max_block_drafts, max_drafts,
                                context_cap - position - 1});
    if (limit <= 0) {
        return 0;
    }
    const auto vocab = static_cast<uint32_t>(df.model->config.vocab_size);
    std::array<int32_t, HistoryCopyDraft::kMaxDrafts> copied_tokens{};
    const int copied = session.history_copy->propose(
        anchor_token, position, limit, copied_tokens,
        [&](uint32_t next) {
            return next >= vocab || session.stops(next);
        });
    if (copied <= 0) {
        return 0;
    }
    df.pending_draft.draft_tokens.resize(static_cast<size_t>(copied));
    for (int i = 0; i < copied; ++i) {
        df.pending_draft.draft_tokens[static_cast<size_t>(i)] =
            static_cast<uint32_t>(copied_tokens[static_cast<size_t>(i)]);
    }
    df.pending_position = position;
    df.pending_from_copy = true;
    return copied;
}

bool propose_qwen27_dflash2(Session& session, uint32_t anchor_token, int32_t position,
                           const sampling::Params& sample) {
    if (!session.model.dense_27b || !session.qwen27_dflash2 ||
        !session.qwen27_dflash2->valid || !session.qwen27_dflash2->model) {
        return false;
    }
    auto& df = *session.qwen27_dflash2;
    const auto& dmodel = *df.model;
    df.tap_buffer.flush_to_state(dmodel, df.state);
    if (session.stops(anchor_token) || position < 0 ||
        position != df.state.committed_length() ||
        anchor_token >= static_cast<uint32_t>(dmodel.config.vocab_size)) {
        df.clear_pending();
        return false;
    }
    if (propose_qwen27_dflash2_copy(session, df, anchor_token, position,
                                    HistoryCopyDraft::kMaxDrafts) > 0) {
        return true;
    }
    const int block_size = dmodel.config.block_size;
    if (!df.sentinel.should_use_draft() ||
        position + block_size > dmodel.config.max_position_embeddings) {
        df.clear_pending();
        return false;
    }
    std::vector<uint32_t> blk_ids(static_cast<size_t>(block_size),
                                  static_cast<uint32_t>(dmodel.config.mask_token_id));
    blk_ids[0] = anchor_token;
    Array blk_embeds = session.model.weights.embedding(
        Array(blk_ids.data(), {block_size}, mx::uint32), embedding_name);
    auto exact_ctx = precision::current();
    exact_ctx.plan = precision::exact;
    const precision::Scope exact_scope(exact_ctx);
    df.pending_draft = dmodel.propose_block_with_embeddings(
        df.state, anchor_token, blk_embeds,
        [&](const Array& h_prop) { return session.model.weights.linear(h_prop, head_name, /*exact_lanes=*/true); },
        sample, position, {}, /*exact_lanes=*/true);
    ++df.stats.propose_calls;
    df.pending_position = position;
    df.pending_from_copy = false;
    return !df.pending_draft.draft_tokens.empty();
}

struct DFlash2BatchLane {
    Session* session;
    uint32_t tok0;
    int32_t position;
    uint32_t remaining_budget;
    sampling::Params sample;
};

static_assert(offsetof(DFlash2BatchLane, tok0) == 8);
static_assert(offsetof(DFlash2BatchLane, position) == 12);
static_assert(offsetof(DFlash2BatchLane, remaining_budget) == 16);
static_assert(offsetof(DFlash2BatchLane, sample) == 24);
static_assert(sizeof(DFlash2BatchLane) == 64 && alignof(DFlash2BatchLane) == 8);

struct DFlash2BatchStep {
    uint32_t tokens[flash_mtp::max_verify_rows];
    uint32_t count;
    bool next_armed;
    bool stopped;
    bool nonfinite;
};

struct FlashTrunkBatchLaneResult {
    std::array<uint32_t, flash_mtp::max_verify_rows> verified{};
    int count = 0;
    bool nonfinite = false;
    std::vector<Array> captured_taps;
};

// Batched Flash-Next / Qwen4 trunk verification for `width` lanes of `rows_per_lane` rows
// when `width * rows_per_lane <= flash_mtp::max_trunk_batch_rows` (2..32 total rows). Keeps every
// exact-lane route (`row_exact_qmv`, `flash_hc_v2`, `delta_state_rows`, `flash_decode_moe`,
// `post_layer_hc_mean4_metal`) at 0 ULP against `verify_flash_trunk_rows`.
std::vector<FlashTrunkBatchLaneResult> verify_flash_trunk_lanes(
    std::span<Session* const> sessions,
    std::span<const uint32_t> ids,
    std::span<const int32_t> lane_positions,
    int rows_per_lane,
    const flash_dflash2::FlashDFlash2TapBuffer& taps,
    std::span<const sampling::Params> samples) {
    constexpr size_t max_lanes = 4;
    const size_t width = sessions.size();
    const int rows = static_cast<int>(width) * rows_per_lane;
    if (width < 2 || width > max_lanes || rows_per_lane < 2 ||
        rows_per_lane > flash_mtp::max_verify_rows || rows_per_lane % 2 != 0 ||
        rows > flash_mtp::max_trunk_batch_rows ||
        ids.size() != static_cast<size_t>(rows) ||
        lane_positions.size() != width ||
        samples.size() != width) {
        throw std::invalid_argument("invalid Flash trunk batch verification dimensions");
    }
    const auto& model = sessions.front()->model;
    if (model.dense_27b || model.glm || model.inkling2 || model.deepseek ||
        model.bailing || model.ernie55 || model.nemochonk || mx::default_device() != mx::Device::gpu) {
        throw std::invalid_argument("Flash trunk verification requires Flash-Next or Qwen4 on GPU");
    }
    const auto& w = model.weights;
    const bool use_fast_weights = !precision::detail::active ||
        (precision::current().effective() & precision::w_mask) != 0;
    std::optional<DecodeHotWeightsScope> hot(std::in_place, w, true, rows, use_fast_weights);
    auto x = embedding(w, ids, {}, embedding_name, streams);
    if (x.dtype() != mx::bfloat16) {
        throw std::runtime_error("Flash DFlash2 verification requires BF16 activations");
    }
    const int layers = static_cast<int>(model.layers.size());
    for (int i = 0; i < layers; ++i) {
        if (model.layers[i].has_ple) {
            if (const auto& src = model.ple_source(static_cast<size_t>(i)); src && src.prefetch) {
                for (size_t n = 0; n < width; ++n) {
                    ple_detail::prefetch(w, model.layers[i].prefix,
                                         ids.subspan(n * static_cast<size_t>(rows_per_lane),
                                                     static_cast<size_t>(rows_per_lane)),
                                         model.eos, sessions[n]->layers[i].ple, src);
                }
            }
        }
    }
    std::array<int32_t, 3 * flash_mtp::max_trunk_batch_rows> position_rows{};
    for (size_t n = 0; n < width; ++n) {
        for (int r = 0; r < rows_per_lane; ++r) {
            const int row_idx = static_cast<int>(n) * rows_per_lane + r;
            std::fill_n(position_rows.begin() + 3 * row_idx, 3, lane_positions[n] + r);
        }
    }
    const Array positions(position_rows.data(), {rows, 3}, mx::int32);
    const auto* moe_setting = std::getenv("VESPERFORGE_FLASH_DECODE_MOE");
    const bool fuse_moe = !moe_setting || std::string_view(moe_setting) == "1";
    const bool hc_v2 = flash_hc_v2::enabled(model.scoped_batch_defaults);
    const bool hc_cross = hc_v2 && flash_hc_v2::cross_write_enabled(model.scoped_batch_defaults);
    const auto* eager_setting = std::getenv("VESPERFORGE_FLASH_DECODE_ASYNC");
    const bool eager = !eager_setting || std::string_view(eager_setting) == "1";
    const int eager_stride = eager ? flash_decode_eval::eager_stride_from_env(rows) : 0;
    HcResidual hc_residual;
    flash_decode_eval::Pending pending(layers, false);

    std::vector<SessionMark> before_trunk;
    before_trunk.reserve(width);
    for (size_t n = 0; n < width; ++n) {
        before_trunk.push_back(sessions[n]->capture_trunk());
    }
    const int marks = rows_per_lane - 1;
    // Mark index: (layer * width + lane) * marks + row
    std::vector<std::optional<transaction::AttentionMark>> after_row(
        static_cast<size_t>(layers) * width * static_cast<size_t>(marks));
    std::vector<std::optional<transaction::PleMark>> ple_after_row(
        static_cast<size_t>(layers) * width * static_cast<size_t>(marks));
    const auto mark_idx = [&](int layer, size_t lane, int r) -> size_t {
        return (static_cast<size_t>(layer) * width + lane) * static_cast<size_t>(marks) +
               static_cast<size_t>(r);
    };

    std::vector<Array> batch_taps(static_cast<size_t>(taps.num_taps), Array(0.0f));
    using attention_detail::projection_row;

    try {
        for (int i = 0; i < layers; ++i) {
            const auto& layer = model.layers[i];
            const auto& prefix = layer.prefix;
            if (layer.has_ple) {
                flush_hc_residual(x, hc_residual);
                const auto ple_prefix = prefix + ".ple.";
                const auto embedding_prefix = ple_prefix + "ple_embedding";
                const auto& ple_src = model.ple_source(static_cast<size_t>(i));
                bool batched_applied = false;
                if (rows_per_lane <= ple_detail::max_verify_batch_rows &&
                    ple_detail::verify_batch_single_pass_enabled()) {
                    std::array<PleCache*, max_lanes> ple_caches{};
                    for (size_t n = 0; n < width; ++n) {
                        ple_caches[n] = &sessions[n]->layers[i].ple;
                    }
                    if (auto batch = ple_detail::prepare_verify_batch(
                            w, ple_prefix, ids, rows_per_lane, model.eos,
                            std::span<PleCache* const>(ple_caches.data(), width), ple_src)) {
                        const auto keys = w.linear(batch->embedded, ple_prefix + "key_proj", true);
                        const auto values = w.linear(batch->embedded, ple_prefix + "value_proj", true);
                        if (auto fused = ple_detail::apply_verify_batch_single_pass(
                                w, ple_prefix, x, keys, values,
                                std::span<PleCache* const>(ple_caches.data(), width), rows_per_lane,
                                batch->token_histories, true,
                                [&](int lane, int r, const PleCache& cache) {
                                    ple_after_row[mark_idx(i, static_cast<size_t>(lane), r)] =
                                        transaction::capture(cache);
                                })) {
                            x = std::move(*fused);
                            batched_applied = true;
                        } else {
                            std::vector<Array> outs;
                            outs.reserve(static_cast<size_t>(rows));
                            for (size_t n = 0; n < width; ++n) {
                                auto& state = sessions[n]->layers[i];
                                for (int r = 0; r < rows_per_lane; ++r) {
                                    const int global_r = static_cast<int>(n) * rows_per_lane + r;
                                    outs.push_back(ple_detail::apply(
                                        w, ple_prefix, projection_row(x, global_r),
                                        projection_row(keys, global_r),
                                        projection_row(values, global_r), state.ple,
                                        batch->token_histories[n][r]));
                                    if (r + 1 < rows_per_lane) {
                                        ple_after_row[mark_idx(i, n, r)] =
                                            transaction::capture(state.ple);
                                    }
                                }
                            }
                            x = x + mx::concatenate(std::move(outs), 0);
                            batched_applied = true;
                        }
                    }
                }
                if (!batched_applied) {
                    std::vector<std::array<std::array<uint32_t, 2>, flash_mtp::max_verify_rows>> histories(width);
                    std::vector<Array> embedded;
                    for (size_t n = 0; n < width; ++n) {
                        auto& state = sessions[n]->layers[i];
                        const auto lane_ids = ids.subspan(n * static_cast<size_t>(rows_per_lane),
                                                          static_cast<size_t>(rows_per_lane));
                        ple_detail::ensure_hash_tables(w, embedding_prefix, model.eos, state.ple, ple_src);
                        const auto history = state.ple.token_history;
                        const bool pack = ple_src || ple_detail::can_pack_pair(w, embedding_prefix, state.ple);
                        for (int r = 0; r < rows_per_lane; r += 2) {
                            if (pack) {
                                auto both = ple_detail::prepare(w, ple_prefix, lane_ids.subspan(r, 2),
                                                                model.eos, state.ple, ple_src, true);
                                histories[n][r] = {state.ple.token_history[1], lane_ids[r]};
                                histories[n][r + 1] = both.token_history;
                                state.ple.token_history = both.token_history;
                                embedded.push_back(std::move(both.embedded));
                                ++ple_pair_gathers;
                            } else {
                                for (int j = r; j < r + 2; ++j) {
                                    auto step = ple_detail::prepare(w, ple_prefix, lane_ids.subspan(j, 1),
                                                                    model.eos, state.ple, ple_src, true);
                                    histories[n][j] = step.token_history;
                                    state.ple.token_history = step.token_history;
                                    embedded.push_back(std::move(step.embedded));
                                }
                            }
                        }
                        state.ple.token_history = history;
                    }
                    const auto all = embedded.size() == 1 ? embedded.front() : mx::concatenate(std::move(embedded), 0);
                    const auto keys = w.linear(all, ple_prefix + "key_proj", true);
                    const auto values = w.linear(all, ple_prefix + "value_proj", true);
                    std::vector<Array> outs;
                    outs.reserve(static_cast<size_t>(rows));
                    for (size_t n = 0; n < width; ++n) {
                        auto& state = sessions[n]->layers[i];
                        for (int r = 0; r < rows_per_lane; ++r) {
                            const int global_r = static_cast<int>(n) * rows_per_lane + r;
                            outs.push_back(ple_detail::apply(
                                w, ple_prefix, projection_row(x, global_r), projection_row(keys, global_r),
                                projection_row(values, global_r), state.ple, histories[n][r]));
                            if (r + 1 < rows_per_lane) {
                                ple_after_row[mark_idx(i, n, r)] = transaction::capture(state.ple);
                            }
                        }
                    }
                    x = x + mx::concatenate(std::move(outs), 0);
                }
            }
            const auto capture_tap = [&](dflash2::TapAdapter source, const Array& input) {
                if (const auto slot = taps.slot_for(i, source)) {
                    auto& tap = batch_taps[static_cast<size_t>(*slot)];
                    tap = taps.feature(input);
                    pending.keep(std::optional<Array>{tap});
                }
            };
            const auto attn = [&](const Array& mixed) {
                capture_tap(dflash2::TapAdapter::NextLayerHcAttnMixed, mixed);
                if (layer.linear) {
                    const auto name = prefix + ".linear_attn";
                    const auto projected = attention_detail::delta_inputs(w, name, mixed, true);
                    const bool fused = gdn::decode_enabled();
                    std::array<AttentionCache*, max_lanes> caches{};
                    for (size_t n = 0; n < width; ++n) {
                        caches[n] = &sessions[n]->layers[i].attention;
                    }
                    if (auto all = attention_detail::delta_state_rows(
                            w, name, projected, {caches.data(), width}, rows_per_lane,
                            attention_detail::DeltaVariant::FlashNext, fused,
                            [&](int lane, int r, const AttentionCache& row) {
                                after_row[mark_idx(i, static_cast<size_t>(lane), r)] = transaction::capture(row);
                            })) {
                        return w.linear(*all, name + ".out_proj", true);
                    }
                    std::vector<Array> outs;
                    outs.reserve(static_cast<size_t>(rows));
                    for (size_t n = 0; n < width; ++n) {
                        auto& state = sessions[n]->layers[i];
                        for (int r = 0; r < rows_per_lane; ++r) {
                            const int global_r = static_cast<int>(n) * rows_per_lane + r;
                            outs.push_back(attention_detail::delta_state(
                                w, name, projected.lane(global_r), state.attention,
                                attention_detail::DeltaVariant::FlashNext, fused));
                            if (r + 1 < rows_per_lane) {
                                after_row[mark_idx(i, n, r)] = transaction::capture(state.attention);
                            }
                        }
                    }
                    return w.linear(mx::concatenate(std::move(outs), 0), name + ".out_proj", true);
                }
                const auto name = prefix + ".self_attn";
                const auto inputs = attention_detail::full_inputs(w, name, mixed, true);
                if (rows_per_lane >= 2 && rows_per_lane <= 8 && rows_per_lane % 2 == 0) {
                    std::array<AttentionCache*, max_lanes> caches{};
                    for (size_t n = 0; n < width; ++n) {
                        caches[n] = &sessions[n]->layers[i].attention;
                    }
                    if (auto out = flash_mtp::full_attention_rows_lanes(
                            w, name, inputs, positions, std::span<AttentionCache* const>(caches.data(), width),
                            rows_per_lane, model.rotary, attention_detail::flash_kv_reuse_enabled(),
                            [&](int lane, int r, const AttentionCache& cache) {
                                after_row[mark_idx(i, static_cast<size_t>(lane), r)] = transaction::capture(cache);
                            })) {
                        return w.linear(*out, name + ".o_proj", true);
                    }
                }
                std::vector<Array> outs;
                outs.reserve(width);
                for (size_t n = 0; n < width; ++n) {
                    auto& state = sessions[n]->layers[i];
                    const int first = static_cast<int>(n) * rows_per_lane;
                    auto lane_pos = mx::slice(positions, {first, 0}, {first + rows_per_lane, 3});
                    outs.push_back(flash_mtp::full_attention_rows(
                        w, name, inputs.segment(first, rows_per_lane), lane_pos,
                        state.attention, model.rotary, attention_detail::flash_kv_reuse_enabled(),
                        [&](int r, const AttentionCache& cache) {
                            after_row[mark_idx(i, n, r)] = transaction::capture(cache);
                        }));
                }
                return w.linear(mx::concatenate(std::move(outs), 0), name + ".o_proj", true);
            };
            auto& expert_plan = sessions.front()->layers[i].decode_moe;
            const auto mlp = [&](const Array& mixed) {
                return moe(model, prefix + ".mlp", mixed, fuse_moe ? &expert_plan : nullptr, true);
            };
            x = hc_layer(w, prefix, x, attn, mlp, hc_v2, true, true, hc_cross ? &hc_residual : nullptr);
            if (taps.slot_for(i, dflash2::TapAdapter::PostLayerHcMean4)) {
                auto completed = hc_residual ? hc_write(x, hc_residual->first, hc_residual->second) : x;
                capture_tap(dflash2::TapAdapter::PostLayerHcMean4, completed);
            }
            for (size_t n = 0; n < width; ++n) {
                keep_cache_roots(pending, sessions[n]->layers[i]);
            }
            if (eager && flash_decode_eval::eager_boundary(i, layers, eager_stride)) {
                if (hc_residual) {
                    vf::async_eval(x, hc_residual->first, hc_residual->second);
                } else {
                    vf::async_eval(x);
                }
            }
        }

        auto fused_readout = [&]() -> std::optional<flash_hc_v2::Result> {
            if (!hc_v2) return std::nullopt;
            if (!hc_residual) return flash_hc_v2::project(w, mixer_name, x, false);
            const flash_hc_v2::ResidualWrite write{hc_residual->first, hc_residual->second};
            auto output = flash_hc_v2::project(w, mixer_name, x, false, &write);
            if (output) {
                ++hc_cross_writes;
            } else {
                flush_hc_residual(x, hc_residual);
            }
            return output;
        }();
        auto mixed = fused_readout ? fused_readout->mixed
            : hc_mix(w, mixer_name, hc_norm(x, w.get(std::string(mixer_name) + ".hc_norm.weight")), true);
        auto scores = w.linear(mixed, head_name, true);
        if (scores.shape() != mx::Shape{rows, vocabulary}) {
            throw std::runtime_error("invalid Flash DFlash2 batch verification logits shape");
        }
        const bool any_sampled = std::any_of(samples.begin(), samples.end(),
                                             [](const sampling::Params& p) { return p.temperature > 0.0f; });
        auto readout = [&] {
            if (!any_sampled) return mtp_readout(scores, false);
            std::array<sampling::Params, flash_mtp::max_trunk_batch_rows> params{};
            for (size_t n = 0; n < width; ++n) {
                for (int r = 0; r < rows_per_lane; ++r) {
                    const int row_idx = static_cast<int>(n) * rows_per_lane + r;
                    params[static_cast<size_t>(row_idx)] = samples[n];
                    params[static_cast<size_t>(row_idx)].flags &= ~sampling::flag_mask;
                    params[static_cast<size_t>(row_idx)].abs_pos += static_cast<uint64_t>(r);
                }
            }
            return sampling::sample_readout(scores, {params.data(), static_cast<size_t>(rows)}, {});
        }();
        pending.eval(readout);
        hot.reset();
        ++verify_device_readouts;

        const auto* words = readout.data<uint32_t>();
        const int stride = readout.shape(1);
        std::vector<FlashTrunkBatchLaneResult> out(width);
        for (size_t n = 0; n < width; ++n) {
            auto& lane_out = out[n];
            bool finite = true;
            for (int r = 0; r < rows_per_lane; ++r) {
                const int row_idx = static_cast<int>(n) * rows_per_lane + r;
                const auto* res = words + stride * row_idx;
                lane_out.verified[static_cast<size_t>(r)] = res[1];
                finite &= (res[0] != 0u);
            }
            if (!finite) {
                sessions[n]->restore_trunk(before_trunk[n]);
                lane_out.nonfinite = true;
                continue;
            }
            const auto lane_ids = ids.subspan(n * static_cast<size_t>(rows_per_lane),
                                              static_cast<size_t>(rows_per_lane));
            int count = 1;
            while (count < rows_per_lane &&
                   lane_out.verified[static_cast<size_t>(count - 1)] == lane_ids[static_cast<size_t>(count)] &&
                   !sessions[n]->stops(lane_out.verified[static_cast<size_t>(count - 1)])) {
                ++count;
            }
            lane_out.count = count;
            if (count < rows_per_lane) {
                for (int i = 0; i < layers; ++i) {
                    if (const auto& mark = after_row[mark_idx(i, n, count - 1)]) {
                        transaction::restore(sessions[n]->layers[i].attention, *mark);
                    }
                    if (const auto& mark = ple_after_row[mark_idx(i, n, count - 1)]) {
                        transaction::restore(sessions[n]->layers[i].ple, *mark);
                    }
                }
            }
            lane_out.captured_taps.reserve(batch_taps.size());
            const int first = static_cast<int>(n) * rows_per_lane;
            for (const auto& t : batch_taps) {
                lane_out.captured_taps.push_back(mx::slice(t, {first, 0}, {first + rows_per_lane, t.shape(1)}));
            }
        }
        return out;
    } catch (...) {
        for (size_t n = 0; n < width; ++n) {
            sessions[n]->restore_trunk(before_trunk[n]);
        }
        throw;
    }
}

void verify_flash_dflash2_lanes(std::span<const DFlash2BatchLane> lanes,
                                std::span<DFlash2BatchStep> steps) {
    constexpr size_t max_lanes = 4;
    const size_t width = lanes.size();
    if (width == 0 || width > max_lanes || steps.size() != width || !lanes.front().session) {
        throw std::invalid_argument("Flash DFlash2 batch requires 1 to 4 lanes");
    }
    const auto& model = lanes.front().session->model;
    if (model.dense_27b || model.glm || model.inkling2 || model.deepseek ||
        model.bailing || model.ernie55 || model.nemochonk || !model.dflash2_model ||
        mx::default_device() != mx::Device::gpu) {
        throw std::invalid_argument("Flash DFlash2 verification requires Flash-Next or Qwen4 on GPU");
    }
    for (size_t n = 0; n < width; ++n) {
        const auto& lane = lanes[n];
        if (!lane.session || lane.position < 0) {
            throw std::invalid_argument("invalid Flash DFlash2 lane session or position");
        }
        validate_dflash2_sampling(lane.sample, false);
    }
    if (width == 1) {
        const auto& lane = lanes.front();
        auto& sess = *lane.session;
        auto& out = steps.front();
        out = {};
        std::vector<uint32_t> committed;
        try {
            const int budget = std::min(static_cast<int>(lane.remaining_budget),
                                        flash_mtp::max_verify_rows);
            verify_flash_dflash2_step(sess, lane.tok0, lane.position, budget, committed, lane.sample);
        } catch (const NonFiniteMtpLogits&) {
            if (sess.flash_dflash2) sess.flash_dflash2->invalidate();
            if (sess.history_copy) sess.history_copy->restart(0);
            out.nonfinite = true;
            return;
        }
        const size_t count = std::min(committed.size(), static_cast<size_t>(flash_mtp::max_verify_rows));
        std::copy_n(committed.begin(), count, out.tokens);
        out.count = static_cast<uint32_t>(count);
        out.stopped = count > 0 && sess.stops(committed[count - 1]);
        out.next_armed = sess.flash_dflash2 &&
            sess.flash_dflash2->has_pending_draft(lane.position + static_cast<int32_t>(count));
        return;
    }

    const auto& dmodel = *model.dflash2_model;
    const auto vocab = static_cast<uint32_t>(vocabulary);
    std::array<int, max_lanes> lane_rows{};
    std::array<bool, max_lanes> lane_from_copy{};
    std::array<std::array<uint32_t, flash_mtp::max_verify_rows>, max_lanes> lane_ids{};
    std::array<SessionMark, max_lanes> trunk_before{};
    std::array<HistoryCopyStats, max_lanes> saved_copy_stats{};
    std::array<bool, max_lanes> lane_history_updated{};
    std::array<std::vector<uint32_t>, max_lanes> saved_pending_draft{};
    std::array<int32_t, max_lanes> saved_pending_pos{};
    std::array<bool, max_lanes> saved_pending_copy{};

    for (size_t n = 0; n < width; ++n) {
        const auto& lane = lanes[n];
        if (&lane.session->model != &model ||
            std::any_of(lanes.begin(), lanes.begin() + n,
                        [&](const DFlash2BatchLane& earlier) { return earlier.session == lane.session; })) {
            throw std::invalid_argument("invalid or repeated Flash DFlash2 lane");
        }
        auto& sess = *lane.session;
        if (!sess.flash_dflash2 || !sess.flash_dflash2->valid ||
            sess.flash_dflash2->model.get() != model.dflash2_model.get()) {
            throw std::logic_error("Flash DFlash2 verification needs an active session");
        }
        auto& df = *sess.flash_dflash2;
        df.tap_buffer.flush_to_state(dmodel, df.state);
        if (df.pending_from_copy && (df.sentinel.bypass || !sess.history_copy || !copy_draft_enabled())) {
            df.clear_pending();
        }
        const bool from_copy = df.pending_from_copy;
        lane_from_copy[n] = from_copy;
        if ((!from_copy && !df.sentinel.should_use_draft()) || !df.has_pending_draft(lane.position) ||
            lane.remaining_budget < 2 || lane.tok0 >= vocab) {
            throw std::invalid_argument("Flash DFlash2 lane is not ready for verification");
        }
        int valid_drafts = 0;
        while (valid_drafts < static_cast<int>(df.pending_draft.size()) &&
               df.pending_draft[static_cast<size_t>(valid_drafts)] < vocab) {
            ++valid_drafts;
        }
        const int max_block = from_copy
            ? flash_mtp::max_verify_rows
            : std::min(dmodel.config.block_size, flash_mtp::max_verify_rows);
        const int rows = flash_dflash2::clamp_even_verify_rows(
            std::min(max_block, valid_drafts + 1), static_cast<int>(lane.remaining_budget));
        if (rows < 2) {
            throw std::invalid_argument("Flash DFlash2 batch verification needs at least 2 rows per lane");
        }
        lane_rows[n] = rows;
        lane_ids[n][0] = lane.tok0;
        for (int r = 1; r < rows; ++r) {
            lane_ids[n][static_cast<size_t>(r)] = df.pending_draft[static_cast<size_t>(r - 1)];
        }
        trunk_before[n] = sess.capture_trunk();
        if (sess.history_copy) {
            saved_copy_stats[n] = sess.history_copy->stats;
        }
        saved_pending_draft[n] = df.pending_draft;
        saved_pending_pos[n] = df.pending_position;
        saved_pending_copy[n] = df.pending_from_copy;
    }

    const auto rollback_all = [&] {
        for (size_t n = 0; n < width; ++n) {
            auto& sess = *lanes[n].session;
            sess.restore_trunk(trunk_before[n]);
            if (sess.history_copy && lane_history_updated[n]) {
                sess.history_copy->restart(lanes[n].position);
                sess.history_copy->stats = saved_copy_stats[n];
            }
            if (sess.flash_dflash2) {
                sess.flash_dflash2->tap_buffer.clear();
                sess.flash_dflash2->pending_draft = saved_pending_draft[n];
                sess.flash_dflash2->pending_position = saved_pending_pos[n];
                sess.flash_dflash2->pending_from_copy = saved_pending_copy[n];
            }
        }
    };

    const bool uniform_rows = std::all_of(lane_rows.begin(), lane_rows.begin() + width,
                                          [&](int r) { return r == lane_rows[0]; });
    const bool batch_trunk = uniform_rows &&
        static_cast<int>(width) * lane_rows[0] <= flash_mtp::max_trunk_batch_rows &&
        !flash_mtp_check();

    std::vector<FlashTrunkBatchLaneResult> trunk_results(width);
    try {
        if (batch_trunk) {
            const int r_per_lane = lane_rows[0];
            std::array<Session*, max_lanes> sess_ptrs{};
            std::array<int32_t, max_lanes> lane_pos{};
            std::array<sampling::Params, max_lanes> lane_samples{};
            std::array<uint32_t, flash_mtp::max_trunk_batch_rows> flat_ids{};
            for (size_t n = 0; n < width; ++n) {
                sess_ptrs[n] = lanes[n].session;
                lane_pos[n] = lanes[n].position;
                lane_samples[n] = lanes[n].sample;
                std::copy_n(lane_ids[n].begin(), r_per_lane,
                            flat_ids.begin() + static_cast<ptrdiff_t>(n) * r_per_lane);
            }
            trunk_results = verify_flash_trunk_lanes(
                {sess_ptrs.data(), width},
                {flat_ids.data(), width * static_cast<size_t>(r_per_lane)},
                {lane_pos.data(), width},
                r_per_lane,
                lanes.front().session->flash_dflash2->tap_buffer,
                {lane_samples.data(), width});
        } else {
            for (size_t n = 0; n < width; ++n) {
                auto& sess = *lanes[n].session;
                auto& df = *sess.flash_dflash2;
                try {
                    auto tr = verify_flash_trunk_rows(
                        sess, {lane_ids[n].data(), static_cast<size_t>(lane_rows[n])},
                        lanes[n].position, {}, &df.tap_buffer, &trunk_results[n].captured_taps,
                        nullptr, lanes[n].sample);
                    std::copy_n(tr.verified.begin(), flash_mtp::max_verify_rows,
                                trunk_results[n].verified.begin());
                    trunk_results[n].count = tr.count;
                    trunk_results[n].nonfinite = false;
                } catch (const NonFiniteMtpLogits&) {
                    sess.restore_trunk(trunk_before[n]);
                    trunk_results[n].nonfinite = true;
                }
            }
        }
    } catch (...) {
        rollback_all();
        throw;
    }

    std::array<flash_dflash2::FlashDFlash2Sentinel, max_lanes> predicted_sentinels{};
    std::vector<flash_dflash2::FlashDFlash2BatchDriver::LaneInput> driver_inputs(width);
    for (size_t n = 0; n < width; ++n) {
        auto& sess = *lanes[n].session;
        auto& df = *sess.flash_dflash2;
        const auto& tr = trunk_results[n];
        auto& in = driver_inputs[n];
        if (tr.nonfinite) {
            in.nonfinite = true;
            continue;
        }
        const int count = tr.count;
        auto predicted = df.sentinel;
        if (lane_from_copy[n]) {
            if (predicted.disabled) {
                predicted.observe_plain_decode(count);
            }
        } else {
            predicted.observe_step(count);
        }
        predicted_sentinels[n] = predicted;
        const uint32_t next_anchor = tr.verified[static_cast<size_t>(count - 1)];
        auto next_sample = lanes[n].sample;
        next_sample.flags &= ~sampling::flag_mask;
        next_sample.abs_pos += static_cast<uint64_t>(count);

        in.state = &df.state;
        in.captured_taps = tr.captured_taps;
        in.verified_rows = lane_rows[n];
        in.committed_count = count;
        in.position = lanes[n].position;
        in.next_anchor = next_anchor;
        in.remaining_budget = static_cast<int>(lanes[n].remaining_budget);
        in.stopped = sess.stops(next_anchor);
        in.nonfinite = false;
        in.allow_draft = predicted.should_use_draft();
        in.next_sample = next_sample;
        in.try_copy_next_fn = [&sess, &updated = lane_history_updated[n],
                               from_copy = lane_from_copy[n],
                               bypass = df.sentinel.bypass,
                               rows = lane_rows[n],
                               ids = lane_ids[n],
                               allow_draft = predicted.should_use_draft(),
                               &dmodel](int committed, uint32_t anchor,
                                        int32_t next_pos) -> std::optional<std::vector<uint32_t>> {
            if (bypass || !sess.history_copy || !copy_draft_enabled()) {
                return std::nullopt;
            }
            const int accepted = committed > 0 ? committed - 1 : 0;
            if (from_copy) {
                sess.history_copy->settle(rows - 1, 0, accepted);
                sess.history_copy->stats.committed += static_cast<uint64_t>(committed);
            } else {
                sess.history_copy->settle(0, rows - 1, accepted);
            }
            sess.history_copy->append({ids.data(), static_cast<size_t>(committed)});
            updated = true;

            if (sess.stops(anchor) || next_pos < 0 || anchor >= static_cast<uint32_t>(vocabulary)) {
                return std::nullopt;
            }
            const int context_cap = sess.context_len > 0
                ? std::min(sess.context_len, dmodel.config.max_position_embeddings)
                : dmodel.config.max_position_embeddings;
            const int limit = std::min({HistoryCopyDraft::kMaxDrafts,
                                        flash_mtp::max_verify_rows - 1,
                                        context_cap - next_pos - 1});
            if (limit <= 0) {
                return std::nullopt;
            }
            std::array<int32_t, HistoryCopyDraft::kMaxDrafts> copied_tokens{};
            const int copied = sess.history_copy->propose(
                anchor, next_pos, limit, copied_tokens,
                [&](uint32_t next) { return next >= static_cast<uint32_t>(vocabulary) || sess.stops(next); });
            if (copied <= 0) {
                return std::nullopt;
            }
            const bool can_replace_with_dflash = allow_draft &&
                next_pos + dmodel.config.block_size <= dmodel.config.max_position_embeddings;
            if (can_replace_with_dflash &&
                copied + 1 < std::min(dmodel.config.block_size, flash_mtp::max_verify_rows)) {
                return std::nullopt;
            }
            std::vector<uint32_t> proposal(static_cast<size_t>(copied));
            for (int i = 0; i < copied; ++i) {
                proposal[static_cast<size_t>(i)] = static_cast<uint32_t>(copied_tokens[static_cast<size_t>(i)]);
            }
            return proposal;
        };
    }

    std::vector<flash_dflash2::FlashDFlash2BatchDriver::LaneOutcome> outcomes;
    try {
        std::vector<Array> deferred_eval;
        flash_dflash2::FlashDFlash2BatchDriver driver(dmodel);
        auto exact_ctx = precision::current();
        exact_ctx.plan = precision::exact;
        const precision::Scope exact_scope(exact_ctx);
        outcomes = driver.commit_and_propose(
            driver_inputs,
            [&](std::span<const uint32_t> blk_ids) {
                return model.weights.embedding(
                    Array(blk_ids.data(), {static_cast<int>(blk_ids.size())}, mx::uint32),
                    embedding_name);
            },
            [&](const Array& h_prop) {
                return model.weights.linear(h_prop, head_name, true);
            },
            deferred_eval,
            /*exact_lanes=*/true);
    } catch (...) {
        rollback_all();
        throw;
    }

    for (size_t n = 0; n < width; ++n) {
        auto& sess = *lanes[n].session;
        auto& df = *sess.flash_dflash2;
        auto& out = steps[n];
        out = {};
        if (trunk_results[n].nonfinite) {
            df.invalidate();
            if (sess.history_copy) {
                sess.history_copy->restart(0);
            }
            out.nonfinite = true;
            continue;
        }
        const int count = trunk_results[n].count;
        const uint64_t lane_accepted = count > 0 ? static_cast<uint64_t>(count - 1) : 0;
        std::copy_n(trunk_results[n].verified.begin(), count, out.tokens);
        out.count = static_cast<uint32_t>(count);
        out.stopped = sess.stops(trunk_results[n].verified[static_cast<size_t>(count - 1)]);
        if (sess.history_copy && !lane_history_updated[n]) {
            if (lane_from_copy[n]) {
                sess.history_copy->settle(lane_rows[n] - 1, 0, static_cast<int>(lane_accepted));
                sess.history_copy->stats.committed += static_cast<uint64_t>(count);
            } else {
                sess.history_copy->settle(0, lane_rows[n] - 1, static_cast<int>(lane_accepted));
            }
            sess.history_copy->append({lane_ids[n].data(), static_cast<size_t>(count)});
        }
        if (!lane_from_copy[n]) {
            ++df.stats.verify_steps;
            df.stats.draft_tokens += static_cast<uint64_t>(lane_rows[n] - 1);
            df.stats.accepted += lane_accepted;
            df.stats.committed += static_cast<uint64_t>(count);
        }
        df.sentinel = predicted_sentinels[n];
        if (!outcomes[n].next_draft.empty()) {
            df.pending_draft = std::move(outcomes[n].next_draft);
            df.pending_position = lanes[n].position + count;
            df.pending_from_copy = outcomes[n].next_from_copy;
            if (outcomes[n].proposed_by_dflash) {
                ++df.stats.propose_calls;
            }
            out.next_armed = true;
        } else {
            df.clear_pending();
            out.next_armed = false;
        }
    }
}

void verify_inkling2_dflash2_lanes(std::span<const DFlash2BatchLane> lanes,
                                   std::span<DFlash2BatchStep> steps) {
    constexpr size_t max_lanes = 4;
    const size_t width = lanes.size();
    if (width == 0 || width > max_lanes || steps.size() != width || !lanes.front().session) {
        throw std::invalid_argument("Inkling2 DFlash2 batch requires 1 to 4 lanes");
    }
    const auto& model = lanes.front().session->model;
    if (!model.inkling2 || !model.dflash2_model || mx::default_device() != mx::Device::gpu) {
        throw std::invalid_argument("Inkling2 DFlash2 batch verification requires Inkling-2 on GPU");
    }
    const precision::Plan active_plan = precision::current().plan;
    if ((active_plan & ~(precision::c_verify_nax_sdpa | precision::k_inkling2_rot4_kv)) != precision::exact) {
        throw std::invalid_argument("unsupported precision plan for Inkling2 DFlash2 verification");
    }
    const bool nax_sdpa =
        (active_plan & precision::c_verify_nax_sdpa) != 0 && inkling2::nax_sdpa_available();
    const bool rot4_plan_nax =
        (active_plan & precision::k_inkling2_rot4_kv) != 0 &&
        inkling2::rot4_kv_available() &&
        mx::metal::is_nax_available();
    const precision::Plan effective_plan =
        (nax_sdpa ? precision::c_verify_nax_sdpa : precision::exact) |
        (active_plan & precision::k_inkling2_rot4_kv);
    const auto& ink_model = *model.inkling2;
    const auto& dmodel = *model.dflash2_model;
    const auto& dcfg = dmodel.config;
    const auto valid_vocab = static_cast<uint32_t>(dcfg.effective_valid_vocab_size());

    for (size_t n = 0; n < width; ++n) {
        const auto& lane = lanes[n];
        if (!lane.session || &lane.session->model != &model ||
            std::any_of(lanes.begin(), lanes.begin() + n,
                        [&](const DFlash2BatchLane& earlier) { return earlier.session == lane.session; })) {
            throw std::invalid_argument("invalid or repeated Inkling2 DFlash2 lane");
        }
        if (lane.position < 0 || lane.remaining_budget < 2 || lane.tok0 >= valid_vocab) {
            throw std::invalid_argument("invalid Inkling2 DFlash2 lane position, budget, or token");
        }
        validate_dflash2_sampling(lane.sample, false);
        if (lane.sample.temperature > 0.0f) {
            throw std::invalid_argument("Inkling-2 DFlash2 supports greedy exact decoding only");
        }
        auto& sess = *lane.session;
        if (!sess.inkling2 || !sess.inkling2_dflash2 || !sess.inkling2_dflash2->valid ||
            sess.inkling2_dflash2->model.get() != model.dflash2_model.get()) {
            throw std::logic_error("Inkling2 DFlash2 verification needs an active session");
        }
        if (sess.inkling2->position() != lane.position) {
            throw std::invalid_argument("Inkling2 DFlash2 position mismatch");
        }
    }

    auto run_serial = [&] {
        for (size_t n = 0; n < width; ++n) {
            const auto& lane = lanes[n];
            auto& sess = *lane.session;
            auto& out = steps[n];
            out = {};
            std::vector<uint32_t> committed;
            bool next_armed = false;
            try {
                sess.inkling2_dflash2->verify_step(
                    ink_model, *sess.inkling2, sess.history_copy,
                    lane.tok0, lane.position, static_cast<int>(lane.remaining_budget),
                    sess.context_len, sess.stop_ids, committed, &next_armed, effective_plan);
            } catch (const std::runtime_error& err) {
                if (std::string_view(err.what()).find("non-finite") != std::string_view::npos) {
                    if (sess.inkling2_dflash2) sess.inkling2_dflash2->invalidate();
                    if (sess.inkling2) sess.inkling2->clear_external_taps();
                    if (sess.history_copy) sess.history_copy->restart(0);
                    out.nonfinite = true;
                    continue;
                }
                throw;
            }
            const size_t count = std::min(committed.size(), static_cast<size_t>(flash_mtp::max_verify_rows));
            std::copy_n(committed.begin(), count, out.tokens);
            out.count = static_cast<uint32_t>(count);
            out.stopped = count > 0 && sess.stops(committed[count - 1]);
            out.next_armed = next_armed;
        }
    };

    if (width == 1 || !inkling2_dflash2_batch_enabled()) {
        run_serial();
        return;
    }

    struct DraftCursor {
        int write_cursor;
        int valid_count;
        int next_pos;
        std::vector<int> ring_positions;
    };

    std::array<inkling2::StepMark, max_lanes> trunk_before{};
    std::array<DraftCursor, max_lanes> saved_cursors{};
    std::array<dflash2::DFlash2Proposal, max_lanes> saved_pending_draft{};
    std::array<int32_t, max_lanes> saved_pending_pos{};
    std::array<Inkling2DFlash2Session::Stats, max_lanes> saved_stats{};
    std::array<flash_dflash2::FlashDFlash2Sentinel, max_lanes> saved_sentinel{};
    std::array<bool, max_lanes> saved_valid{};
    std::array<HistoryCopyStats, max_lanes> saved_copy_stats{};

    for (size_t n = 0; n < width; ++n) {
        auto& sess = *lanes[n].session;
        auto& df = *sess.inkling2_dflash2;
        trunk_before[n] = sess.inkling2->capture_step_mark();
        saved_cursors[n] = DraftCursor{
            df.state.write_cursor, df.state.valid_count, df.state.next_pos, df.state.ring_positions};
        saved_pending_draft[n] = df.pending_draft;
        saved_pending_pos[n] = df.pending_position;
        saved_stats[n] = df.stats;
        saved_sentinel[n] = df.sentinel;
        saved_valid[n] = df.valid;
        if (sess.history_copy) {
            saved_copy_stats[n] = sess.history_copy->stats;
        }
    }

    const auto rollback_all = [&] {
        for (size_t n = 0; n < width; ++n) {
            auto& sess = *lanes[n].session;
            sess.inkling2->restore_step_mark(trunk_before[n]);
            if (sess.inkling2_dflash2) {
                auto& df = *sess.inkling2_dflash2;
                df.state.write_cursor = saved_cursors[n].write_cursor;
                df.state.valid_count = saved_cursors[n].valid_count;
                df.state.next_pos = saved_cursors[n].next_pos;
                df.state.ring_positions = saved_cursors[n].ring_positions;
                df.pending_draft = saved_pending_draft[n];
                df.pending_position = saved_pending_pos[n];
                df.stats = saved_stats[n];
                df.sentinel = saved_sentinel[n];
                df.valid = saved_valid[n];
            }
            if (sess.history_copy) {
                sess.history_copy->restart(lanes[n].position);
                sess.history_copy->stats = saved_copy_stats[n];
            }
        }
    };

    const int cohort_draft_cap = std::max(0, (16 / static_cast<int>(width)) - 1);
    std::array<std::array<int32_t, dsv41::MAX_COPY_BATCH_EMIT>, max_lanes> lane_tokens{};
    std::array<int, max_lanes> lane_rows{};
    std::array<bool, max_lanes> lane_from_copy{};
    std::array<bool, max_lanes> lane_sentinel_allowed{};
    std::array<bool, max_lanes> lane_keep_draft_active{};
    std::array<int, max_lanes> lane_eff_row_limit{};
    std::vector<size_t> pre_propose_indices;
    std::vector<Inkling2DFlash2BatchDriver::PreProposeItem> pre_propose_items;
    pre_propose_indices.reserve(width);
    pre_propose_items.reserve(width);

    const auto embed_fn = [&](std::span<const int32_t> blk_ids) {
        return inkling2::embed_tokens_norm(ink_model, blk_ids);
    };
    const auto lm_head_fn = [&](const Array& h_prop) {
        return inkling2::compute_raw_logits(h_prop, ink_model, true);
    };

    try {
        for (size_t n = 0; n < width; ++n) {
            const auto& lane = lanes[n];
            auto& sess = *lane.session;
            auto& df = *sess.inkling2_dflash2;
            lane_tokens[n][0] = static_cast<int32_t>(lane.tok0);
            lane_rows[n] = 1;
            lane_from_copy[n] = false;
            lane_sentinel_allowed[n] = true;
            lane_keep_draft_active[n] = true;

            if (lane.position + 1 > dcfg.max_position_embeddings) {
                lane_keep_draft_active[n] = false;
                continue;
            }
            const int capacity_rows = sess.context_len > 0
                ? sess.context_len
                : ink_model.config.max_position_embeddings;
            const int row_limit = std::min({
                static_cast<int>(lane.remaining_budget) - 1,
                capacity_rows - lane.position - 1,
                ink_model.config.swa_ring_slack - 1,
                dsv41::MAX_COPY_BATCH_EMIT - 1,
            });
            const auto is_stop = [&](uint32_t tok) { return sess.stops(tok); };
            int copied = 0;
            if (sess.history_copy && copy_draft_enabled() && row_limit > 0 && cohort_draft_cap > 0) {
                const int copy_cap = std::min({
                    row_limit,
                    inkling2::inkling2_copy_cap(lane.position, static_cast<int>(width)),
                    cohort_draft_cap,
                });
                if (copy_cap > 0) {
                    copied = sess.history_copy->propose(
                        lane.tok0, lane.position, copy_cap,
                        std::span{lane_tokens[n]}.subspan(1), is_stop);
                }
            }
            if (copied > 0) {
                lane_from_copy[n] = true;
                lane_rows[n] = 1 + copied;
                continue;
            }

            const bool sentinel_allowed = df.sentinel.should_use_draft();
            lane_sentinel_allowed[n] = sentinel_allowed;
            const int draft_pos_limit = std::max(0, dcfg.max_position_embeddings - lane.position - 1);
            const bool lane_rot4_nax = rot4_plan_nax && lane.session->inkling2->has_rot4_pages();
            const int effective_row_limit = std::min({
                row_limit,
                draft_pos_limit,
                inkling2::inkling2_dspark_pos_cap(
                    lane.position, static_cast<int>(width), nax_sdpa, lane_rot4_nax),
                cohort_draft_cap,
            });
            lane_eff_row_limit[n] = effective_row_limit;
            if (sentinel_allowed && !df.has_pending_draft(lane.position) &&
                effective_row_limit > 0 && !is_stop(lane.tok0) &&
                lane.position + dcfg.block_size <= dcfg.max_position_embeddings) {
                pre_propose_indices.push_back(n);
                pre_propose_items.push_back({&df.state, lane.tok0, lane.position});
            }
        }

        Inkling2DFlash2BatchDriver driver(dmodel);
        if (!pre_propose_items.empty()) {
            auto exact_ctx = precision::current();
            exact_ctx.plan = precision::exact;
            const precision::Scope exact_scope(exact_ctx);
            auto pre_proposals = driver.propose_batch(
                pre_propose_items, embed_fn, lm_head_fn, /*exact_lanes=*/true);
            for (size_t k = 0; k < pre_propose_indices.size(); ++k) {
                const size_t n = pre_propose_indices[k];
                auto& df = *lanes[n].session->inkling2_dflash2;
                df.pending_draft = std::move(pre_proposals[k]);
                df.pending_position = lanes[n].position;
                ++df.stats.propose_calls;
            }
        }

        for (size_t n = 0; n < width; ++n) {
            if (lane_from_copy[n] || !lane_keep_draft_active[n]) {
                continue;
            }
            const auto& lane = lanes[n];
            auto& df = *lane.session->inkling2_dflash2;
            const bool sentinel_allowed = lane_sentinel_allowed[n];
            int valid_drafts = 0;
            if (sentinel_allowed && df.pending_position == lane.position) {
                while (valid_drafts < static_cast<int>(df.pending_draft.draft_tokens.size()) &&
                       df.pending_draft.draft_tokens[static_cast<size_t>(valid_drafts)] < valid_vocab) {
                    ++valid_drafts;
                }
            }
            const int rows = (sentinel_allowed && df.pending_position == lane.position &&
                              valid_drafts > 0 && lane_eff_row_limit[n] > 0)
                ? std::min({dcfg.block_size, valid_drafts + 1, lane_eff_row_limit[n] + 1})
                : 1;
            if (rows < 2) {
                lane_rows[n] = 1;
                lane_keep_draft_active[n] = lane.position + dcfg.block_size <= dcfg.max_position_embeddings;
            } else {
                lane_rows[n] = rows;
                for (int r = 1; r < rows; ++r) {
                    lane_tokens[n][static_cast<size_t>(r)] =
                        static_cast<int32_t>(df.pending_draft.draft_tokens[static_cast<size_t>(r - 1)]);
                }
            }
        }

        // Phase 2: Single batched 48-visit Inkling-2 trunk verification across all W lanes.
        std::vector<inkling2::PrefillLane> verify_lanes;
        std::vector<std::span<const uint32_t>> per_lane_stops;
        verify_lanes.reserve(width);
        per_lane_stops.reserve(width);
        for (size_t n = 0; n < width; ++n) {
            auto& sess = *lanes[n].session;
            verify_lanes.push_back({&*sess.inkling2,
                                    {lane_tokens[n].data(), static_cast<size_t>(lane_rows[n])}});
            per_lane_stops.push_back(sess.stop_ids);
        }

        std::vector<inkling2::MtpVerifyResult> verify_results(width);
        std::array<bool, max_lanes> lane_nonfinite{};
        try {
            verify_results = inkling2::forward_mtp_verify_batch(
                ink_model, verify_lanes, effective_plan, {}, per_lane_stops);
        } catch (const std::runtime_error& err) {
            if (std::string_view(err.what()).find("non-finite") == std::string_view::npos) {
                throw;
            }
            // Isolate non-finite lanes without contaminating healthy lanes.
            for (size_t n = 0; n < width; ++n) {
                try {
                    auto single = inkling2::forward_mtp_verify_batch(
                        ink_model, std::span<const inkling2::PrefillLane>(&verify_lanes[n], 1),
                        precision::exact, per_lane_stops[n]);
                    verify_results[n] = std::move(single[0]);
                } catch (const std::runtime_error& lane_err) {
                    if (std::string_view(lane_err.what()).find("non-finite") == std::string_view::npos) {
                        throw;
                    }
                    lane_nonfinite[n] = true;
                }
            }
        }

        // Phase 3: Batched DFlash2 context commit + next-step proposal.
        std::array<std::vector<Array>, max_lanes> ext_taps{};
        std::array<int, max_lanes> ext_valid_tail{};
        std::array<flash_dflash2::FlashDFlash2Sentinel, max_lanes> predicted_sentinels{};
        std::vector<Inkling2DFlash2BatchDriver::LaneInput> driver_inputs(width);

        for (size_t n = 0; n < width; ++n) {
            auto& sess = *lanes[n].session;
            auto& df = *sess.inkling2_dflash2;
            auto& in = driver_inputs[n];
            if (lane_nonfinite[n]) {
                in.nonfinite = true;
                continue;
            }
            const auto& vr = verify_results[n];
            const int kept = vr.kept_inputs;
            const uint32_t next_anchor = static_cast<uint32_t>(vr.emitted.back());
            auto predicted = df.sentinel;
            if (lane_from_copy[n]) {
                // HistoryCopy steps do not alter DFlash2 sentinel stats.
            } else if (lane_rows[n] >= 2) {
                predicted.observe_step(kept);
            } else if (!lane_sentinel_allowed[n] && predicted.disabled) {
                predicted.observe_plain_decode(1);
            }
            predicted_sentinels[n] = predicted;

            if (lane_keep_draft_active[n]) {
                ext_taps[n] = sess.inkling2->take_external_taps(&ext_valid_tail[n]);
            }

            in.state = &df.state;
            in.captured_taps = ext_taps[n];
            in.committed_count = kept;
            in.valid_tail_start = ext_valid_tail[n];
            in.position = lanes[n].position;
            in.next_anchor = next_anchor;
            in.remaining_budget = static_cast<int>(lanes[n].remaining_budget);
            in.stopped = sess.stops(next_anchor);
            in.nonfinite = false;
            in.commit_taps = lane_keep_draft_active[n];
            in.allow_draft = !sess.history_copy.has_value() && lane_keep_draft_active[n] &&
                             predicted.should_use_draft();
        }

        std::vector<Array> deferred_eval;
        auto outcomes = [&] {
            auto exact_ctx = precision::current();
            exact_ctx.plan = precision::exact;
            const precision::Scope exact_scope(exact_ctx);
            return driver.commit_and_propose(
                driver_inputs, embed_fn, lm_head_fn, deferred_eval, /*exact_lanes=*/true);
        }();

        // Phase 4: Finalize per-lane state, stats, history_copy, and output steps.
        for (size_t n = 0; n < width; ++n) {
            auto& sess = *lanes[n].session;
            auto& df = *sess.inkling2_dflash2;
            auto& out = steps[n];
            out = {};
            if (lane_nonfinite[n]) {
                df.invalidate();
                sess.inkling2->clear_external_taps();
                if (sess.history_copy) {
                    sess.history_copy->restart(0);
                }
                out.nonfinite = true;
                continue;
            }
            const auto& vr = verify_results[n];
            const int kept = vr.kept_inputs;
            const size_t count = std::min(vr.emitted.size(), static_cast<size_t>(flash_mtp::max_verify_rows));
            for (size_t k = 0; k < count; ++k) {
                out.tokens[k] = static_cast<uint32_t>(vr.emitted[k]);
            }
            out.count = static_cast<uint32_t>(count);
            out.stopped = count > 0 && sess.stops(out.tokens[count - 1]);

            if (outcomes[n].invalidated) {
                df.invalidate();
                sess.inkling2->clear_external_taps();
            }

            if (lane_from_copy[n]) {
                if (sess.history_copy) {
                    const int copied = lane_rows[n] - 1;
                    sess.history_copy->settle(copied, copied, vr.accepted_drafts);
                    std::array<uint32_t, dsv41::MAX_COPY_BATCH_EMIT> kept_inputs{};
                    for (int i = 0; i < kept; ++i) {
                        kept_inputs[static_cast<size_t>(i)] =
                            static_cast<uint32_t>(lane_tokens[n][static_cast<size_t>(i)]);
                    }
                    sess.history_copy->append({kept_inputs.data(), static_cast<size_t>(kept)});
                    sess.history_copy->stats.committed += static_cast<uint64_t>(kept);
                }
            } else if (lane_rows[n] >= 2) {
                const int drafted = lane_rows[n] - 1;
                ++df.stats.verify_steps;
                df.stats.draft_tokens += static_cast<uint64_t>(drafted);
                df.stats.accepted += static_cast<uint64_t>(vr.accepted_drafts);
                df.stats.committed += static_cast<uint64_t>(kept);
                if (sess.history_copy) {
                    sess.history_copy->settle(0, drafted, vr.accepted_drafts);
                    std::array<uint32_t, dsv41::MAX_COPY_BATCH_EMIT> kept_inputs{};
                    for (int i = 0; i < kept; ++i) {
                        kept_inputs[static_cast<size_t>(i)] =
                            static_cast<uint32_t>(lane_tokens[n][static_cast<size_t>(i)]);
                    }
                    sess.history_copy->append({kept_inputs.data(), static_cast<size_t>(kept)});
                }
            } else {
                if (!lane_sentinel_allowed[n]) {
                    ++df.stats.sentinel_disabled_steps;
                }
                ++df.stats.committed;
                if (sess.history_copy) {
                    sess.history_copy->append({&lanes[n].tok0, 1});
                }
            }
            df.sentinel = predicted_sentinels[n];
            if (!outcomes[n].next_draft.empty() && df.valid) {
                df.pending_draft.draft_tokens = std::move(outcomes[n].next_draft);
                df.pending_position = lanes[n].position + kept;
                if (outcomes[n].proposed_by_dflash) {
                    ++df.stats.propose_calls;
                }
                out.next_armed = true;
            } else {
                df.clear_pending();
                out.next_armed = false;
            }
        }
    } catch (...) {
        rollback_all();
        throw;
    }
}

void verify_qwen27_dflash2_lanes(std::span<const DFlash2BatchLane> lanes,
                                  std::span<DFlash2BatchStep> steps,
                                  std::span<const GreedyGrammarOracle> grammars = {}) {
    constexpr size_t max_lanes = qwen27_pair_sdpa::max_lanes;
    const size_t width = lanes.size();
    if (width == 0 || width > max_lanes || steps.size() != width || !lanes.front().session ||
        (!grammars.empty() && grammars.size() != width)) {
        throw std::invalid_argument("Qwen27 DFlash2 batch requires 1 to 4 lanes");
    }
    const auto& model = lanes.front().session->model;
    if (!model.dense_27b || !model.dflash2_model || mx::default_device() != mx::Device::gpu) {
        throw std::invalid_argument("Qwen27 DFlash2 verification requires Qwen3.8-27B on GPU");
    }
    const auto& dmodel = *model.dflash2_model;
    if (precision::current().has(precision::c_verify_nax_qmv)) {
        model.validate_qwen27_dflash2_nax();
    }
    const auto vocab = static_cast<uint32_t>(dmodel.config.vocab_size);
    const size_t num_layers = model.layers.size();
    if (model.dflash2_qwen27_layers.size() != num_layers) {
        throw std::logic_error("Qwen27 DFlash2 layer metadata uninitialized");
    }
    for (size_t n = 0; n < width; ++n) {
        const auto& lane = lanes[n];
        const bool has_grammar = !grammars.empty() && static_cast<bool>(grammars[n]);
        validate_dflash2_sampling(lane.sample, has_grammar);
        if (has_grammar && precision::current().has(precision::c_verify_nax_qmv)) {
            throw std::invalid_argument("unsupported precision plan for constrained DFlash2 verification");
        }
        if ((precision::current().effective() & dflash2_nax_verify) && lane.sample.temperature > 0.0f) {
            throw std::invalid_argument("DFlash2 NAX verification requires greedy decoding");
        }
    }
    const int max_block = std::min(dmodel.config.block_size, flash_mtp::max_verify_rows);
    int rows_per_lane = max_block;
    std::array<bool, max_lanes> lane_from_copy{};
    std::array<bool, max_lanes> lane_history_updated{};
    std::array<HistoryCopyStats, max_lanes> saved_copy_stats{};
    for (size_t n = 0; n < width; ++n) {
        const auto& lane = lanes[n];
        if (!lane.session || &lane.session->model != &model ||
            std::any_of(lanes.begin(), lanes.begin() + n,
                        [&](const DFlash2BatchLane& earlier) { return earlier.session == lane.session; })) {
            throw std::invalid_argument("invalid or repeated Qwen27 DFlash2 lane");
        }
        auto& sess = *lane.session;
        if (!sess.qwen27_dflash2 || !sess.qwen27_dflash2->valid ||
            sess.qwen27_dflash2->model.get() != model.dflash2_model.get()) {
            throw std::logic_error("Qwen27 DFlash2 verification needs an active session");
        }
        auto& df = *sess.qwen27_dflash2;
        df.tap_buffer.flush_to_state(dmodel, df.state);
        if (df.pending_from_copy && (df.sentinel.bypass || !sess.history_copy || !copy_draft_enabled())) {
            df.clear_pending();
        }
        const bool from_copy = df.pending_from_copy;
        lane_from_copy[n] = from_copy;
        if (sess.history_copy) {
            saved_copy_stats[n] = sess.history_copy->stats;
        }
        if ((!from_copy && !df.sentinel.should_use_draft()) || !df.has_pending_draft(lane.position) ||
            lane.remaining_budget < 2 || lane.tok0 >= vocab) {
            throw std::invalid_argument("Qwen27 DFlash2 lane is not ready for verification");
        }
        int valid_drafts = 0;
        while (valid_drafts < static_cast<int>(df.pending_draft.draft_tokens.size()) &&
               df.pending_draft.draft_tokens[static_cast<size_t>(valid_drafts)] < vocab) {
            ++valid_drafts;
        }
        const int lane_rows = std::min({max_block, valid_drafts + 1,
                                        static_cast<int>(lane.remaining_budget)});
        rows_per_lane = std::min(rows_per_lane, lane_rows);
    }
    if (rows_per_lane < 2) {
        throw std::invalid_argument("Qwen27 DFlash2 verification needs at least 2 rows per lane");
    }

    std::vector<std::vector<qwen35::Cache>> lane_caches(width);
    for (size_t n = 0; n < width; ++n) {
        lane_caches[n].resize(num_layers);
        for (size_t i = 0; i < num_layers; ++i) {
            lane_caches[n][i] = std::move(lanes[n].session->layers[i].dense);
        }
    }
    struct RestoreCaches {
        std::span<const DFlash2BatchLane> lanes;
        std::vector<std::vector<qwen35::Cache>>& caches;
        size_t num_layers;
        ~RestoreCaches() {
            for (size_t n = 0; n < lanes.size(); ++n) {
                for (size_t i = 0; i < num_layers; ++i) {
                    lanes[n].session->layers[i].dense = std::move(caches[n][i]);
                }
            }
        }
    } cache_guard{lanes, lane_caches, num_layers};

    std::vector<Qwen27DFlash2Driver::Lane> driver_lanes;
    driver_lanes.reserve(width);
    for (size_t n = 0; n < width; ++n) {
        auto& sess = *lanes[n].session;
        auto& df = *sess.qwen27_dflash2;
        driver_lanes.push_back({
            lane_caches[n],
            lanes[n].tok0,
            df.pending_draft,
            lanes[n].position,
            [&sess](uint32_t token) { return sess.stops(token); },
            df.state,
            lanes[n].sample,
            [&sentinel = df.sentinel, budget = lanes[n].remaining_budget,
             from_copy = lane_from_copy[n]](int committed) {
                if (budget - static_cast<uint32_t>(committed) <= 1) return false;
                auto predicted = sentinel;
                if (from_copy) {
                    if (predicted.disabled) predicted.observe_plain_decode(committed);
                } else {
                    predicted.observe_step(committed);
                }
                return predicted.should_use_draft();
            },
            [&sess, &df, &updated = lane_history_updated[n], tok0 = lanes[n].tok0,
             budget = lanes[n].remaining_budget, from_copy = lane_from_copy[n],
             rows_per_lane, max_block, vocab, width](int committed, uint32_t anchor,
                                                     int32_t next_pos) -> std::optional<dflash2::DFlash2Proposal> {
                if (df.sentinel.bypass || !sess.history_copy || !copy_draft_enabled()) {
                    return std::nullopt;
                }
                const uint32_t next_remaining = budget - static_cast<uint32_t>(committed);
                if (next_remaining <= 1 || sess.stops(anchor) || next_pos < 0 || anchor >= vocab) {
                    return std::nullopt;
                }
                const int accepted = committed > 0 ? committed - 1 : 0;
                if (from_copy) {
                    sess.history_copy->settle(rows_per_lane - 1, 0, accepted);
                    sess.history_copy->stats.committed += static_cast<uint64_t>(committed);
                } else {
                    sess.history_copy->settle(0, rows_per_lane - 1, accepted);
                }
                std::array<uint32_t, flash_mtp::max_verify_rows> committed_inputs{};
                committed_inputs[0] = tok0;
                for (int r = 1; r < committed; ++r) {
                    committed_inputs[static_cast<size_t>(r)] =
                        df.pending_draft.draft_tokens[static_cast<size_t>(r - 1)];
                }
                sess.history_copy->append({committed_inputs.data(), static_cast<size_t>(committed)});
                updated = true;

                const int context_cap = sess.context_len > 0
                    ? std::min(sess.context_len, df.model->config.max_position_embeddings)
                    : df.model->config.max_position_embeddings;
                const int limit = std::min({HistoryCopyDraft::kMaxDrafts, max_block - 1,
                                            static_cast<int>(next_remaining) - 1,
                                            context_cap - next_pos - 1});
                if (limit <= 0) {
                    return std::nullopt;
                }
                std::array<int32_t, HistoryCopyDraft::kMaxDrafts> copied_tokens{};
                const int copied = sess.history_copy->propose(
                    anchor, next_pos, limit, copied_tokens,
                    [&](uint32_t next) { return next >= vocab || sess.stops(next); });
                if (copied <= 0) {
                    return std::nullopt;
                }
                if (width >= 2 && copied < 3 && copied < limit) {
                    auto predicted = df.sentinel;
                    if (from_copy) {
                        if (predicted.disabled) predicted.observe_plain_decode(committed);
                    } else {
                        predicted.observe_step(committed);
                    }
                    if (predicted.should_use_draft()) {
                        return std::nullopt;
                    }
                }
                dflash2::DFlash2Proposal proposal;
                proposal.draft_tokens.resize(static_cast<size_t>(copied));
                for (int i = 0; i < copied; ++i) {
                    proposal.draft_tokens[static_cast<size_t>(i)] =
                        static_cast<uint32_t>(copied_tokens[static_cast<size_t>(i)]);
                }
                return proposal;
            },
            !grammars.empty() ? grammars[n] : GreedyGrammarOracle{},
        });
    }

    Qwen27DFlash2Driver driver(model.weights, model.dflash2_qwen27_layers, model.rotary, dmodel);
    std::vector<Qwen27DFlash2Driver::Result> results;
    try {
        results = driver.verify(driver_lanes, rows_per_lane);
    } catch (...) {
        for (size_t n = 0; n < width; ++n) {
            if (!lane_history_updated[n]) continue;
            auto& sess = *lanes[n].session;
            if (sess.history_copy) {
                sess.history_copy->restart(lanes[n].position);
                sess.history_copy->stats = saved_copy_stats[n];
            }
        }
        throw;
    }

    for (size_t n = 0; n < width; ++n) {
        auto& sess = *lanes[n].session;
        auto& df = *sess.qwen27_dflash2;
        auto& out = steps[n];
        out = {};
        if (results[n].nonfinite) {
            if (precision::current().effective() & dflash2_nax_verify) throw NonFiniteMtpLogits();
            df.invalidate();
            if (sess.history_copy) {
                sess.history_copy->restart(0);
            }
            out.nonfinite = true;
            continue;
        }
        const int committed = static_cast<int>(results[n].tokens.size());
        const uint64_t lane_accepted = committed > 0 ? static_cast<uint64_t>(committed - 1) : 0;
        std::copy_n(results[n].tokens.begin(), committed, out.tokens);
        out.count = static_cast<uint32_t>(committed);
        out.stopped = results[n].stopped;
        if (lane_from_copy[n]) {
            if (df.sentinel.disabled) {
                df.sentinel.observe_plain_decode(committed);
            }
        } else {
            ++df.stats.verify_steps;
            df.stats.draft_tokens += static_cast<uint64_t>(rows_per_lane - 1);
            df.stats.accepted += lane_accepted;
            df.stats.committed += static_cast<uint64_t>(committed);
            df.sentinel.observe_step(committed);
        }
        if (sess.history_copy && !lane_history_updated[n]) {
            if (lane_from_copy[n]) {
                sess.history_copy->settle(rows_per_lane - 1, 0, static_cast<int>(lane_accepted));
                sess.history_copy->stats.committed += static_cast<uint64_t>(committed);
            } else {
                sess.history_copy->settle(0, rows_per_lane - 1, static_cast<int>(lane_accepted));
            }
            std::array<uint32_t, flash_mtp::max_verify_rows> committed_inputs{};
            committed_inputs[0] = lanes[n].tok0;
            for (int r = 1; r < committed; ++r) {
                committed_inputs[static_cast<size_t>(r)] = results[n].tokens[static_cast<size_t>(r - 1)];
            }
            sess.history_copy->append({committed_inputs.data(), static_cast<size_t>(committed)});
        }

        const uint32_t next_remaining = lanes[n].remaining_budget - static_cast<uint32_t>(committed);
        if (next_remaining > 1 && results[n].next_draft &&
            (results[n].next_from_copy || df.sentinel.should_use_draft())) {
            df.pending_draft = std::move(*results[n].next_draft);
            df.pending_position = lanes[n].position + committed;
            df.pending_from_copy = results[n].next_from_copy;
            if (!results[n].next_from_copy) {
                ++df.stats.propose_calls;
            }
            out.next_armed = !df.pending_draft.draft_tokens.empty();
        } else {
            df.clear_pending();
            out.next_armed = false;
        }
    }
}

void verify_qwen27_dflash2_step(Session& session, uint32_t tok0, int32_t position,
                              int remaining_budget, std::vector<uint32_t>& committed_out,
                              const sampling::Params& sample, bool* out_next_armed,
                              const GreedyGrammarOracle* grammar = nullptr) {
    committed_out.clear();
    if (out_next_armed) {
        *out_next_armed = false;
    }
    if (!session.model.dense_27b || !session.model.dflash2_model ||
        mx::default_device() != mx::Device::gpu) {
        throw std::invalid_argument("Qwen27 DFlash2 verification requires Qwen3.8-27B on GPU");
    }
    if (!session.qwen27_dflash2 || !session.qwen27_dflash2->valid || !session.qwen27_dflash2->model) {
        throw std::logic_error("Qwen27 DFlash2 verification needs an active session");
    }
    auto& df = *session.qwen27_dflash2;
    const auto& dmodel = *df.model;
    if (precision::current().has(precision::c_verify_nax_qmv)) {
        session.model.validate_qwen27_dflash2_nax();
    }
    const auto vocab = static_cast<uint32_t>(dmodel.config.vocab_size);
    if (tok0 >= vocab) {
        throw std::invalid_argument("Qwen27 DFlash2 verification token exceeds vocabulary");
    }
    if (remaining_budget <= 0) {
        return;
    }
    df.tap_buffer.flush_to_state(dmodel, df.state);

    const bool sentinel_allowed = df.sentinel.should_use_draft();
    bool from_copy = false;
    int valid_drafts = 0;
    if (df.pending_position == position && !df.pending_draft.draft_tokens.empty()) {
        if (df.pending_from_copy) {
            if (!df.sentinel.bypass && session.history_copy && copy_draft_enabled()) {
                from_copy = true;
            } else {
                df.clear_pending();
            }
        }
        if (from_copy || sentinel_allowed) {
            while (valid_drafts < static_cast<int>(df.pending_draft.draft_tokens.size()) &&
                   df.pending_draft.draft_tokens[static_cast<size_t>(valid_drafts)] < vocab) {
                ++valid_drafts;
            }
        }
    }
    if (valid_drafts == 0 && remaining_budget >= 2) {
        const int copied = propose_qwen27_dflash2_copy(session, df, tok0, position, remaining_budget - 1);
        if (copied > 0) {
            from_copy = true;
            valid_drafts = copied;
        }
    }
    const int max_block = std::min(dmodel.config.block_size, flash_mtp::max_verify_rows);
    const int rows = (valid_drafts > 0)
        ? std::min({max_block, valid_drafts + 1, remaining_budget})
        : 0;
    if (rows < 2) {
        std::optional<precision::Scope> exact_scope;
        const bool exact_tail = precision::current().has(precision::c_verify_nax_qmv);
        if (exact_tail) {
            auto context = precision::current();
            context.plan = precision::exact;
            exact_scope.emplace(context);
        }
        const uint32_t next_tok = decode_dflash2_row(session, tok0, position, sample, vocab, exact_tail, grammar);
        df.clear_pending();
        if (!sentinel_allowed) {
            ++df.stats.sentinel_disabled_steps;
        }
        committed_out.push_back(next_tok);
        ++df.stats.committed;
        if (session.history_copy) {
            session.history_copy->settle(0, 0, 0);
        }
        if (!sentinel_allowed && df.sentinel.disabled) {
            df.sentinel.observe_plain_decode(1);
        }
        if (remaining_budget > 1 && !session.stops(next_tok)) {
            auto next_sample = sample;
            next_sample.flags &= ~sampling::flag_mask;
            ++next_sample.abs_pos;
            auto context = precision::current();
            context.plan = precision::exact;
            const precision::Scope exact(context);
            const bool armed = propose_qwen27_dflash2(session, next_tok, position + 1, next_sample);
            if (out_next_armed) {
                *out_next_armed = armed;
            }
        }
        return;
    }

    const DFlash2BatchLane lane{&session, tok0, position, static_cast<uint32_t>(remaining_budget), sample};
    DFlash2BatchStep step{};
    verify_qwen27_dflash2_lanes({&lane, 1}, {&step, 1},
                                grammar ? std::span<const GreedyGrammarOracle>{grammar, 1}
                                        : std::span<const GreedyGrammarOracle>{});
    if (step.nonfinite) {
        throw NonFiniteMtpLogits();
    }
    committed_out.assign(step.tokens, step.tokens + step.count);
    if (out_next_armed) {
        *out_next_armed = step.next_armed;
    }
}

// Set VESPERFORGE_COPY_DRAFT=0 to verify only the head's draft pair (the stock control of an
// A/B run). The default adds copy rows from the session's own history.
bool copy_draft_enabled() {
    const auto* value = std::getenv("VESPERFORGE_COPY_DRAFT");
    return !value || std::string_view(value) != "0";
}

// Verify [tok0, draft1] and, when the session's history continues the current 6-gram past
// draft1, the copy rows after it (4, 6 or 8 rows in all, at most `max_rows`). `max_rows`
// bounds the rows the caller can take: its remaining tokens and the session's context.
void verify_flash_mtp2(Session& session, uint32_t tok0, uint32_t draft1, int32_t position,
                       MtpStep& result, std::span<float> logits, int max_rows = 2, float* probabilities = nullptr,
                       const GreedyGrammarOracle* grammar = nullptr) {
    if (max_rows < 2) {
        throw std::invalid_argument("Flash MTP verification needs room for two rows");
    }
    std::array<uint32_t, flash_mtp::max_verify_rows> ids{tok0, draft1};
    int rows = 2;
    auto* head = session.flash_mtp && session.flash_mtp->valid ? &*session.flash_mtp : nullptr;
    const int first_level = flash_mtp::CopyHistory::levels.front();
    if (head && logits.empty() && max_rows >= first_level && copy_draft_enabled() && !session.stops(draft1)) {
        const int limit = std::min({head->copy.level(), max_rows, flash_mtp::max_verify_rows}) - 2;
        const int copied = head->copy.propose(tok0, draft1, limit, std::span(ids).subspan(2), [&](uint32_t token) {
            return token >= static_cast<uint32_t>(vocabulary) || session.stops(token);
        });
        // Copy steps keep even row counts.
        const int even = (2 + copied) & ~1;
        rows = even >= first_level ? even : 2;
    }
    try {
        verify_flash_mtp_rows(session, {ids.data(), static_cast<size_t>(rows)}, position, result, logits,
                              probabilities, grammar);
    } catch (const NonFiniteMtpLogits&) {
        if (!probabilities) {
            throw;
        }
        // The row verifier already restored the trunk and head caches.
        if (head) {
            head->invalidate();
        }
        result = {{}, 0, UINT32_MAX};
        return;
    }
    if (head) {
        head->copy.settle(rows, static_cast<int>(result.count));
    }
}

void verify_flash_mtp2_sampled(Session& session, uint32_t tok0, uint32_t draft1, int32_t position,
                               uint32_t max_rows, const sampling::Params& sample,
                               std::span<const uint32_t> seen0_words, MtpStep& result,
                               const GreedyGrammarOracle* grammar = nullptr) {
    const auto& model = session.model;
    if (model.dense_27b || model.glm || !model.flash_mtp || mx::default_device() != mx::Device::gpu) {
        throw std::invalid_argument("sampled Flash MTP verification requires Flash-Next or Qwen4 on GPU");
    }
    if (max_rows < 2) {
        throw std::invalid_argument("Flash MTP verification needs room for two rows");
    }
    if (!std::isfinite(sample.temperature) || !(sample.temperature > 0.0f) ||
        !std::isfinite(sample.presence_penalty)) {
        throw std::invalid_argument("sampled MTP verification requires finite sampling parameters");
    }
    if (!session.flash_mtp || !session.flash_mtp->valid || !session.flash_mtp->pending ||
        !session.flash_mtp->consumed) {
        throw std::logic_error("Flash MTP verification needs a drafted session");
    }
    auto& head = *session.flash_mtp;
    if (head.pending_position + 1 != position) {
        throw std::invalid_argument("MTP verification position does not follow the head");
    }
    if (tok0 >= static_cast<uint32_t>(vocabulary) || draft1 >= static_cast<uint32_t>(vocabulary)) {
        throw std::invalid_argument("MTP verification token exceeds the vocabulary");
    }
    const size_t word_count = (static_cast<size_t>(vocabulary) + 31u) / 32u;
    const bool has_grammar = grammar != nullptr && static_cast<bool>(*grammar);
    const bool has_seen = (sample.flags & sampling::flag_seen) != 0 && sample.presence_penalty != 0.0f;
    if (has_seen && seen0_words.size() != word_count) {
        throw std::invalid_argument("sampling seen bitmap has the wrong number of words");
    }
    if (!head.sampled_draft || head.sampled_draft->token != draft1 ||
        head.sampled_draft->abs_pos != sample.abs_pos) {
        head.invalidate();
        result = {{}, 0, UINT32_MAX};
        return;
    }
    if (session.flash_dflash2) {
        session.flash_dflash2->invalidate();
    }
    const Array q_probs = head.sampled_draft->q_probs;
    const auto before = session.capture_trunk();
    const std::array<uint32_t, 2> ids{tok0, draft1};
    Array scores{0.0f};
    FlashRow0Marks row0_marks;
    auto trunk = verify_flash_trunk_rows(session, ids, position, {}, nullptr, nullptr, &head, {},
                                         nullptr, nullptr, &scores, 2, &row0_marks);

    const auto rollback_all = [&] {
        session.restore_trunk(before);
        head.invalidate();
        result = {{}, 0, UINT32_MAX};
    };

    sampling::Params params0 = sample;
    if (has_grammar) {
        params0.flags |= sampling::flag_mask;
    } else {
        params0.flags &= ~sampling::flag_mask;
    }
    if (!has_seen) {
        params0.flags &= ~sampling::flag_seen;
    }
    std::vector<uint32_t> mask_scratch;
    if (has_grammar) {
        mask_scratch.resize(word_count);
        if (!grammar->fill_mask(grammar->ctx, 0, mask_scratch.data(), word_count)) {
            rollback_all();
            return;
        }
    }
    const auto seen0_span = has_seen ? seen0_words : std::span<const uint32_t>{};
    auto row0_scores = mx::slice(scores, {0, 0}, {1, vocabulary});
    auto r0 = sampling::rejection_verify_row0(
        row0_scores, q_probs, draft1, params0,
        has_grammar ? std::span<const uint32_t>(mask_scratch) : std::span<const uint32_t>{},
        seen0_span);
    mx::eval(r0);
    const auto* r0_words = r0.data<uint32_t>();
    if (!r0_words[0]) {
        rollback_all();
        return;
    }
    const uint32_t emitted0 = r0_words[2];
    const bool accepted = (r0_words[1] != 0u) && !session.stops(emitted0);
    if (has_grammar && !grammar->advance_token(grammar->ctx, 0, emitted0)) {
        rollback_all();
        return;
    }

    std::vector<uint32_t> seen1_buf;
    uint32_t emitted1 = emitted0;
    if (accepted) {
        sampling::Params params1 = params0;
        params1.abs_pos = sample.abs_pos + 1u;
        if (has_grammar && !grammar->fill_mask(grammar->ctx, 1, mask_scratch.data(), word_count)) {
            rollback_all();
            return;
        }
        std::span<const uint32_t> seen1_span;
        if (has_seen) {
            seen1_buf.assign(seen0_words.begin(), seen0_words.end());
            if ((draft1 >> 5) < seen1_buf.size()) {
                seen1_buf[draft1 >> 5] |= 1u << (draft1 & 31u);
            }
            seen1_span = seen1_buf;
        }
        auto row1_scores = mx::slice(scores, {1, 0}, {2, vocabulary});
        auto r1 = sampling::sample_readout(
            row1_scores, {&params1, 1},
            has_grammar ? std::span<const uint32_t>(mask_scratch) : std::span<const uint32_t>{},
            seen1_span);
        mx::eval(r1);
        const auto* r1_words = r1.data<uint32_t>();
        if (!r1_words[0]) {
            rollback_all();
            return;
        }
        emitted1 = r1_words[1];
        if (has_grammar && !grammar->advance_token(grammar->ctx, 1, emitted1)) {
            rollback_all();
            return;
        }
    }

    if (!accepted) {
        const int layers = static_cast<int>(model.layers.size());
        for (int i = 0; i < layers; ++i) {
            if (row0_marks.attention[i]) {
                transaction::restore(session.layers[i].attention, *row0_marks.attention[i]);
            }
            if (row0_marks.ple[i]) {
                transaction::restore(session.layers[i].ple, *row0_marks.ple[i]);
            }
        }
    }

    ++head.stats.verify_steps;
    ++flash_mtp::totals.verify_steps;
    head.sampled_draft.reset();
    const int count = accepted ? 2 : 1;
    if (accepted) {
        ++head.stats.accepted;
        ++flash_mtp::totals.accepted;
        result.tokens[0] = draft1;
        result.tokens[1] = emitted1;
    } else {
        result.tokens[0] = emitted0;
        result.tokens[1] = emitted0;
    }
    for (int k = 2; k < flash_mtp::max_verify_rows; ++k) {
        result.tokens[k] = result.tokens[count - 1];
    }
    result.count = static_cast<uint32_t>(count);
    head.stats.committed += result.count;
    flash_mtp::totals.committed += result.count;
    head.copy.append(std::span<const uint32_t>(ids.data(), static_cast<size_t>(count)));
    result.draft = UINT32_MAX;

    const int last = count - 1;
    const uint32_t last_emitted = result.tokens[last];
    if (session.stops(last_emitted) || result.count + 1u >= max_rows) {
        if (count == 1) {
            head.pending = flash_mtp::own_row(trunk.head_rows, 0);
            head.pending_position = position;
            head.consumed = false;
        } else {
            head.invalidate();
        }
        return;
    }

    if (has_grammar) {
        const bool ok_mask = grammar->fill_mask(grammar->ctx, count, mask_scratch.data(), word_count);
        const bool any_allowed = ok_mask && std::any_of(mask_scratch.begin(), mask_scratch.end(),
                                                        [](uint32_t word) { return word != 0u; });
        if (!any_allowed) {
            head.invalidate();
            return;
        }
    }

    sampling::Params params_next = params0;
    params_next.abs_pos = sample.abs_pos + static_cast<uint64_t>(count);
    std::vector<uint32_t> seen_next_buf;
    std::span<const uint32_t> seen_next_span;
    if (has_seen) {
        seen_next_buf = (count == 2) ? std::move(seen1_buf)
                                     : std::vector<uint32_t>(seen0_words.begin(), seen0_words.end());
        if ((last_emitted >> 5) < seen_next_buf.size()) {
            seen_next_buf[last_emitted >> 5] |= 1u << (last_emitted & 31u);
        }
        seen_next_span = seen_next_buf;
    }

    const auto head_before = transaction::capture(head.attention);
    const auto stats_before = head.stats;
    const auto totals_before = flash_mtp::totals;
    FlashHeadBuffers buffers;
    buffers.watch(head.attention);
    auto fold_hidden = (count == 2) ? trunk.head_rows : flash_mtp::rows(trunk.head_rows, 0, 1);
    auto draft_scores = flash_mtp_draft_scores(model, head, fold_hidden,
                                               Array(result.tokens, {count}, mx::uint32));
    auto drafted = sampling::sample_draft_probs(
        draft_scores, params_next,
        has_grammar ? std::span<const uint32_t>(mask_scratch) : std::span<const uint32_t>{},
        seen_next_span);
    std::vector<Array> roots{drafted.readout, drafted.q_probs};
    flash_mtp::retain(roots, head);
    buffers.wait();
    mx::eval(std::move(roots));
    const auto* next_out = drafted.readout.data<uint32_t>();
    if (!next_out[0]) {
        transaction::restore(head.attention, head_before);
        head.stats = stats_before;
        flash_mtp::totals = totals_before;
        head.invalidate();
        return;
    }
    const uint32_t next_draft = next_out[1];
    head.pending = flash_mtp::own_row(trunk.head_rows, last);
    head.pending_position = position + last;
    head.consumed = true;
    head.sampled_draft = flash_mtp::SampledDraft{std::move(drafted.q_probs), next_draft, params_next.abs_pos};
    result.draft = next_draft;
}

// One verification lane: a drafted Flash session and its pair [tok0, draft1] at
// positions [position, position + 1].
struct MtpLane {
    Session* session;
    uint32_t tok0;
    uint32_t draft1;
    int32_t position;
    // Most rows the lane can commit (its remaining tokens and context). A single Flash lane
    // with four or more adds copy rows. Wider batches verify the pair.
    uint32_t max_rows = 2;
};

struct SampledMtpLane {
    Session* session;
    uint32_t tok0;
    uint32_t draft1;
    int32_t position;
    uint32_t max_rows;
    sampling::Params sample;
    const uint32_t* seen0;
    size_t seen0_words;
};

thread_local std::array<uint64_t, 5> mtp_batch_steps_by_width{};

// Width-W Flash MTP verification: 2W trunk rows [lane0 tok0, lane0 draft1, lane1 tok0, ...]
// in one pass. Every lane commits exactly what `verify_flash_mtp2` commits for it alone,
// bit for bit: shared projections, the router and the fused MoE use the exact-lane routes
// (row-exact QMV over 2W rows, the per-row router GEMV and `flash_decode_moe` with 2W
// requests), HC-v2 is row independent, and each lane's GDN rows, paired QSA attention and
// PLE history advance through its own caches exactly as the one-lane verification does.
// A lane whose draft is rejected restores its row-0 marks (one plain decode of tok0); a
// lane that accepts keeps both rows. The head then drafts one token per lane.
void verify_flash_mtp_lanes(std::span<const MtpLane> lanes, std::span<MtpStep> results,
                            float* probabilities = nullptr) {
    constexpr size_t max_lanes = 4;
    const size_t width = lanes.size();
    if (width < 1 || width > max_lanes || results.size() != width || !lanes.front().session) {
        throw std::invalid_argument("Flash MTP batch needs 1 to 4 drafted sessions");
    }
    const auto& model = lanes.front().session->model;
    if (model.dense_27b || model.glm || !model.flash_mtp || mx::default_device() != mx::Device::gpu) {
        throw std::invalid_argument("Flash MTP verification requires Flash-Next with its head on GPU");
    }
    if (width == 1) {
        const auto& lane = lanes.front();
        const auto fused_before = flash_decode_moe::counts.layers;
        try {
            verify_flash_mtp2(*lane.session, lane.tok0, lane.draft1, lane.position, results.front(), {},
                              static_cast<int>(std::min<uint32_t>(lane.max_rows, flash_mtp::max_verify_rows)), probabilities);
        } catch (const NonFiniteMtpLogits&) {
            lane.session->flash_mtp->invalidate();
            results.front() = {{0, 0}, 0, std::numeric_limits<uint32_t>::max()};
        }
        flash_batch_counts.fused_moe_layers_by_width[width] +=
            flash_decode_moe::counts.layers - fused_before;
        ++mtp_batch_steps_by_width[width];
        return;
    }
    std::array<uint32_t, 2 * max_lanes> ids{};
    std::vector<int32_t> position_rows;
    for (size_t n = 0; n < width; ++n) {
        const auto& lane = lanes[n];
        if (lane.max_rows < 2) {
            throw std::invalid_argument("Flash MTP verification needs room for two rows");
        }
        if (!lane.session || &lane.session->model != &model ||
            std::any_of(lanes.begin(), lanes.begin() + n,
                        [&](const auto& earlier) { return earlier.session == lane.session; })) {
            throw std::invalid_argument("invalid or repeated Flash MTP batch session");
        }
        const auto& head = lane.session->flash_mtp;
        if (!head || !head->valid || !head->pending || !head->consumed) {
            throw std::logic_error("Flash MTP verification needs a drafted session");
        }
        if (head->pending_position + 1 != lane.position) {
            throw std::invalid_argument("MTP verification position does not follow the head");
        }
        if (lane.tok0 >= static_cast<uint32_t>(vocabulary) ||
            lane.draft1 >= static_cast<uint32_t>(vocabulary)) {
            throw std::invalid_argument("MTP verification token exceeds the vocabulary");
        }
        if (lane.session->flash_dflash2) {
            lane.session->flash_dflash2->invalidate();
        }
        ids[2 * n] = lane.tok0;
        ids[2 * n + 1] = lane.draft1;
        position_rows.insert(position_rows.end(), 3, lane.position);
        position_rows.insert(position_rows.end(), 3, lane.position + 1);
    }
    const int rows = static_cast<int>(2 * width);

    const auto& w = model.weights;
    const bool use_fast_weights = !precision::detail::active ||
        (precision::current().effective() & precision::w_mask) != 0;
    // More than four rows always take the original weights (the hot overlay serves 1-4 rows).
    std::optional<DecodeHotWeightsScope> hot(std::in_place, w, true, rows, use_fast_weights);
    auto x = embedding(w, {ids.data(), static_cast<size_t>(rows)}, {}, embedding_name, streams);
    if (x.dtype() != mx::bfloat16) {
        throw std::runtime_error("Flash MTP verification requires BF16 activations");
    }
    const int layers = static_cast<int>(model.layers.size());
    for (int i = 0; i < layers; ++i) {
        if (model.layers[i].has_ple) {
            if (const auto& src = model.ple_source(static_cast<size_t>(i)); src && src.prefetch) {
                for (size_t n = 0; n < width; ++n) {
                    ple_detail::prefetch(w, model.layers[i].prefix, {ids.data() + 2 * n, 2},
                                         model.eos, lanes[n].session->layers[i].ple, src);
                }
            }
        }
    }
    const auto* moe_setting = std::getenv("VESPERFORGE_FLASH_DECODE_MOE");
    const bool fuse_moe = !moe_setting || std::string_view(moe_setting) == "1";
    const bool hc_v2 = flash_hc_v2::enabled(model.scoped_batch_defaults);
    const bool hc_cross = hc_v2 && flash_hc_v2::cross_write_enabled(model.scoped_batch_defaults);
    const auto* eager_setting = std::getenv("VESPERFORGE_FLASH_DECODE_ASYNC");
    const bool eager = !eager_setting || std::string_view(eager_setting) == "1";
    const int eager_stride = eager ? flash_decode_eval::eager_stride_from_env(rows) : 0;
    HcResidual hc_residual;
    flash_decode_eval::Pending pending(layers, false);
    // A lane with non-finite scores can restore its frontier before both rows.
    struct TrunkMark {
        transaction::AttentionMark attention;
        transaction::PleMark ple;
    };
    std::vector<TrunkMark> before_pair;
    before_pair.reserve(layers * width);
    // Row-0 marks per (layer, lane).
    std::vector<std::optional<transaction::AttentionMark>> after_first(layers * width);
    std::vector<std::optional<transaction::PleMark>> ple_after_first(layers * width);
    using attention_detail::projection_row;
    const auto pair_rows = [](const Array& a, int n) {
        return mx::slice(a, {2 * n, 0}, {2 * n + 2, a.shape(1)});
    };

    for (int i = 0; i < layers; ++i) {
        const auto& layer = model.layers[i];
        const auto& prefix = layer.prefix;
        for (const auto& lane : lanes) {
            const auto& state = lane.session->layers[i];
            before_pair.push_back({transaction::capture(state.attention), transaction::capture(state.ple)});
        }
        if (layer.has_ple) {
            flush_hc_residual(x, hc_residual);
            const auto ple_prefix = prefix + ".ple.";
            const auto embedding_prefix = ple_prefix + "ple_embedding";
            const auto& ple_src = model.ple_source(static_cast<size_t>(i));
            bool batched_applied = false;
            if (ple_detail::verify_batch_single_pass_enabled()) {
                std::array<PleCache*, max_lanes> ple_caches{};
                for (size_t n = 0; n < width; ++n) {
                    ple_caches[n] = &lanes[n].session->layers[i].ple;
                }
                if (auto batch = ple_detail::prepare_verify_batch(
                        w, ple_prefix, {ids.data(), static_cast<size_t>(rows)}, 2, model.eos,
                        std::span<PleCache* const>(ple_caches.data(), width), ple_src)) {
                    const auto keys = w.linear(batch->embedded, ple_prefix + "key_proj", true);
                    const auto values = w.linear(batch->embedded, ple_prefix + "value_proj", true);
                    if (auto fused = ple_detail::apply_verify_batch_single_pass(
                            w, ple_prefix, x, keys, values,
                            std::span<PleCache* const>(ple_caches.data(), width), 2,
                            batch->token_histories, true,
                            [&](int lane, int, const PleCache& cache) {
                                ple_after_first[i * width + static_cast<size_t>(lane)] =
                                    transaction::capture(cache);
                            })) {
                        x = std::move(*fused);
                        batched_applied = true;
                    } else {
                        std::vector<Array> outs;
                        outs.reserve(static_cast<size_t>(rows));
                        for (size_t n = 0; n < width; ++n) {
                            auto& state = lanes[n].session->layers[i];
                            const int r = static_cast<int>(2 * n);
                            outs.push_back(ple_detail::apply(
                                w, ple_prefix, projection_row(x, r), projection_row(keys, r),
                                projection_row(values, r), state.ple, batch->token_histories[n][0]));
                            ple_after_first[i * width + n] = transaction::capture(state.ple);
                            outs.push_back(ple_detail::apply(
                                w, ple_prefix, projection_row(x, r + 1), projection_row(keys, r + 1),
                                projection_row(values, r + 1), state.ple, batch->token_histories[n][1]));
                        }
                        x = x + mx::concatenate(std::move(outs), 0);
                        batched_applied = true;
                    }
                }
            }
            if (!batched_applied) {
                std::vector<ple_detail::Step> firsts, seconds;
                std::vector<Array> embedded;
                for (size_t n = 0; n < width; ++n) {
                    auto& state = lanes[n].session->layers[i];
                    const uint32_t* pair = ids.data() + 2 * n;
                    ple_detail::ensure_hash_tables(w, embedding_prefix, model.eos, state.ple, ple_src);
                    const auto history = state.ple.token_history;
                    ple_detail::Step first{Array(0.0f), history};
                    ple_detail::Step second{Array(0.0f), history};
                    if (ple_src || ple_detail::can_pack_pair(w, embedding_prefix, state.ple)) {
                        auto both = ple_detail::prepare(w, ple_prefix, {pair, 2}, model.eos, state.ple,
                                                        ple_src, true);
                        first.token_history = {history[1], pair[0]};
                        second.token_history = both.token_history;
                        embedded.push_back(std::move(both.embedded));
                        ++ple_pair_gathers;
                    } else {
                        first = ple_detail::prepare(w, ple_prefix, {pair, 1}, model.eos, state.ple, ple_src, true);
                        state.ple.token_history = first.token_history;
                        second = ple_detail::prepare(w, ple_prefix, {pair + 1, 1}, model.eos, state.ple,
                                                     ple_src, true);
                        embedded.push_back(mx::concatenate({first.embedded, second.embedded}, 0));
                    }
                    state.ple.token_history = history;
                    firsts.push_back(std::move(first));
                    seconds.push_back(std::move(second));
                }
                auto all = mx::concatenate(std::move(embedded), 0);
                const auto keys = w.linear(all, ple_prefix + "key_proj", true);
                const auto values = w.linear(all, ple_prefix + "value_proj", true);
                std::vector<Array> outs;
                for (size_t n = 0; n < width; ++n) {
                    auto& state = lanes[n].session->layers[i];
                    const int r = static_cast<int>(2 * n);
                    outs.push_back(ple_detail::apply(w, ple_prefix, projection_row(x, r), projection_row(keys, r),
                                                     projection_row(values, r), state.ple, firsts[n].token_history));
                    ple_after_first[i * width + n] = transaction::capture(state.ple);
                    outs.push_back(ple_detail::apply(w, ple_prefix, projection_row(x, r + 1),
                                                     projection_row(keys, r + 1), projection_row(values, r + 1),
                                                     state.ple, seconds[n].token_history));
                }
                x = x + mx::concatenate(std::move(outs), 0);
            }
        }
        const auto attn = [&](const Array& mixed) {
            std::vector<Array> outs;
            if (layer.linear) {
                const auto name = prefix + ".linear_attn";
                const auto projected = attention_detail::delta_inputs(w, name, mixed, true);
                const bool fused = gdn::decode_enabled();
                std::array<AttentionCache*, max_lanes> caches{};
                for (size_t n = 0; n < width; ++n) {
                    caches[n] = &lanes[n].session->layers[i].attention;
                }
                if (auto rows = attention_detail::delta_state_rows(
                        w, name, projected, {caches.data(), width}, 2,
                        attention_detail::DeltaVariant::FlashNext, fused,
                        [&](int n, int, const AttentionCache& row0) {
                            after_first[i * width + n] = transaction::capture(row0);
                        })) {
                    return w.linear(*rows, name + ".out_proj", true);
                }
                for (size_t n = 0; n < width; ++n) {
                    auto& state = lanes[n].session->layers[i];
                    const int r = static_cast<int>(2 * n);
                    outs.push_back(attention_detail::delta_state(
                        w, name, projected.lane(r), state.attention,
                        attention_detail::DeltaVariant::FlashNext, fused));
                    after_first[i * width + n] = transaction::capture(state.attention);
                    outs.push_back(attention_detail::delta_state(
                        w, name, projected.lane(r + 1), state.attention,
                        attention_detail::DeltaVariant::FlashNext, fused));
                }
                return w.linear(mx::concatenate(std::move(outs), 0), name + ".out_proj", true);
            }
            const auto name = prefix + ".self_attn";
            const auto inputs = attention_detail::full_inputs(w, name, mixed, true);
            const Array positions(position_rows.data(), {rows, 3}, mx::int32);
            if (width > 1) {
                std::array<AttentionCache*, max_lanes> caches{};
                for (size_t n = 0; n < width; ++n) {
                    caches[n] = &lanes[n].session->layers[i].attention;
                }
                if (auto out = flash_mtp::full_attention_pair_lanes(
                        w, name, inputs, positions, std::span<AttentionCache* const>(caches.data(), width),
                        model.rotary, attention_detail::flash_kv_reuse_enabled(),
                        [&](int n, const AttentionCache& cache) {
                            after_first[i * width + n] = transaction::capture(cache);
                        })) {
                    return w.linear(*out, name + ".o_proj", true);
                }
            }
            for (size_t n = 0; n < width; ++n) {
                auto& state = lanes[n].session->layers[i];
                const int r = static_cast<int>(2 * n);
                outs.push_back(flash_mtp::full_attention_rows(
                    w, name, inputs.segment(r, 2), pair_rows(positions, static_cast<int>(n)),
                    state.attention, model.rotary, attention_detail::flash_kv_reuse_enabled(),
                    [&](int, const AttentionCache& cache) {
                        after_first[i * width + n] = transaction::capture(cache);
                    }));
            }
            return w.linear(mx::concatenate(std::move(outs), 0), name + ".o_proj", true);
        };
        // Every lane binds the same fused plan; the first lane's cache holds it.
        auto& expert_plan = lanes.front().session->layers[i].decode_moe;
        const auto fused_before = flash_decode_moe::counts.layers;
        const auto mlp = [&](const Array& mixed) {
            return moe(model, prefix + ".mlp", mixed, fuse_moe ? &expert_plan : nullptr, true);
        };
        x = hc_layer(w, prefix, x, attn, mlp, hc_v2, true, true, hc_cross ? &hc_residual : nullptr);
        flash_batch_counts.fused_moe_layers_by_width[width] +=
            flash_decode_moe::counts.layers - fused_before;
        for (const auto& lane : lanes) {
            keep_cache_roots(pending, lane.session->layers[i]);
        }
        if (eager && flash_decode_eval::eager_boundary(i, layers, eager_stride)) {
            if (hc_residual) {
                vf::async_eval(x, hc_residual->first, hc_residual->second);
            } else {
                vf::async_eval(x);
            }
        }
    }

    const auto head_rows = hc_residual ? hc_write(x, hc_residual->first, hc_residual->second) : x;
    auto fused_readout = [&]() -> std::optional<flash_hc_v2::Result> {
        if (!hc_v2) {
            return std::nullopt;
        }
        if (!hc_residual) {
            return flash_hc_v2::project(w, mixer_name, x, false);
        }
        const flash_hc_v2::ResidualWrite write{hc_residual->first, hc_residual->second};
        auto output = flash_hc_v2::project(w, mixer_name, x, false, &write);
        if (output) {
            ++hc_cross_writes;
        } else {
            flush_hc_residual(x, hc_residual);
        }
        return output;
    }();
    auto mixed = fused_readout ? fused_readout->mixed
        : hc_mix(w, mixer_name, hc_norm(x, w.get(std::string(mixer_name) + ".hc_norm.weight")), true);
    auto scores = w.linear(mixed, head_name, true);
    if (scores.shape() != mx::Shape{rows, vocabulary}) {
        throw std::runtime_error("invalid Flash MTP verification logits shape");
    }
    auto readout = mtp_readout(scores, probabilities != nullptr);
    pending.eval(readout, head_rows);
    hot.reset();
    ++verify_device_readouts;
    const auto* words = readout.data<uint32_t>();
    const int stride = readout.shape(1);

    std::vector<flash_mtp::State*> heads;
    std::vector<Array> draft_hidden, draft_tokens;
    std::array<size_t, max_lanes> head_lanes{};
    for (size_t n = 0; n < width; ++n) {
        const auto& lane = lanes[n];
        auto& session = *lane.session;
        auto& head = *session.flash_mtp;
        auto& result = results[n];
        const auto* lane_words = words + 2 * stride * n;
        if (!lane_words[0] || !lane_words[stride]) {
            for (int i = 0; i < layers; ++i) {
                auto& state = session.layers[i];
                const auto& mark = before_pair[i * width + n];
                transaction::restore(state.attention, mark.attention);
                transaction::restore(state.ple, mark.ple);
            }
            // Zero committed rows and no proposal let the caller retry plain decode.
            head.invalidate();
            result = {{0, 0}, 0, std::numeric_limits<uint32_t>::max()};
            continue;
        }
        const uint32_t verified0 = lane_words[1];
        const uint32_t verified1 = lane_words[stride + 1];
        if (probabilities) {
            auto* lane_probabilities = probabilities + n * flash_mtp::max_verify_rows;
            lane_probabilities[0] = std::bit_cast<float>(lane_words[2]);
            lane_probabilities[1] = std::bit_cast<float>(lane_words[stride + 2]);
        }
        const bool accepted = verified0 == lane.draft1 && !session.stops(verified0);
        if (!accepted) {
            for (int i = 0; i < layers; ++i) {
                if (after_first[i * width + n]) {
                    transaction::restore(session.layers[i].attention, *after_first[i * width + n]);
                }
                if (ple_after_first[i * width + n]) {
                    transaction::restore(session.layers[i].ple, *ple_after_first[i * width + n]);
                }
            }
        }
        ++head.stats.verify_steps;
        ++flash_mtp::totals.verify_steps;
        const auto lane_rows = pair_rows(head_rows, static_cast<int>(n));
        if (accepted) {
            ++head.stats.accepted;
            ++flash_mtp::totals.accepted;
            result.tokens[0] = lane.draft1;
            result.tokens[1] = verified1;
            result.count = 2;
            const uint32_t next_ids[] = {lane.draft1, verified1};
            draft_hidden.push_back(lane_rows);
            draft_tokens.push_back(Array(next_ids, {2}, mx::uint32));
        } else {
            result.tokens[0] = verified0;
            result.tokens[1] = verified0;
            result.count = 1;
            draft_hidden.push_back(flash_mtp::rows(lane_rows, 0, 1));
            draft_tokens.push_back(Array(&verified0, {1}, mx::uint32));
        }
        // Unused slots repeat the last committed token, as in the single-lane result.
        std::fill(std::begin(result.tokens) + 2, std::end(result.tokens), result.tokens[result.count - 1]);
        head_lanes[heads.size()] = n;
        heads.push_back(&head);
        head.copy.append(std::span(ids).subspan(2 * n, result.count));
        head.stats.committed += result.count;
        flash_mtp::totals.committed += result.count;
        const int last = static_cast<int>(result.count) - 1;
        head.pending = flash_mtp::own_row(lane_rows, last);
        head.pending_position = lane.position + last;
        head.consumed = true;
    }
    before_pair.clear();
    after_first.clear();
    ple_after_first.clear();
    if (heads.empty()) {
        ++mtp_batch_steps_by_width[width];
        return;
    }
    std::vector<flash_mtp::DraftShortlist> next_shortlists;
    std::vector<flash_mtp::DraftTier> draft_tiers;
    next_shortlists.reserve(heads.size());
    draft_tiers.reserve(heads.size());
    for (size_t n = 0; n < heads.size(); ++n) {
        const size_t lane = head_lanes[n];
        auto& result = results[lane];
        auto shortlist = heads[n]->shortlist;
        if (model.flash_mtp->shortlist) {
            shortlist.commit({result.tokens, result.count}, lanes[lane].position + 1);
        }
        draft_tiers.push_back(shortlist.tier());
        next_shortlists.push_back(shortlist);
    }
    // Pending rows were taken above from the verified trunk rows; the drafts read them too.
    auto drafts = flash_mtp_draft_tokens(model, heads, draft_hidden, draft_tokens, draft_tiers);
    std::vector<Array> roots{drafts};
    for (auto* head : heads) {
        flash_mtp::retain(roots, *head);
    }
    mx::eval(std::move(roots));
    const auto* draft_ids = drafts.data<uint32_t>();
    for (size_t n = 0; n < heads.size(); ++n) {
        const size_t lane = head_lanes[n];
        auto& result = results[lane];
        result.draft = draft_ids[n];
        heads[n]->shortlist = next_shortlists[n];
    }
    ++mtp_batch_steps_by_width[width];
}

// Width-W Flash sampled MTP verification with exact rejection sampling under Plan::EXACT.
void verify_flash_mtp_sampled_lanes(std::span<const SampledMtpLane> lanes,
                                    std::span<MtpStep> results) {
    constexpr size_t max_lanes = 4;
    const size_t width = lanes.size();
    if (width < 1 || width > max_lanes || results.size() != width || !lanes.front().session) {
        throw std::invalid_argument("Flash sampled MTP batch needs 1 to 4 drafted sessions");
    }
    const auto& model = lanes.front().session->model;
    if (model.dense_27b || model.glm || !model.flash_mtp || mx::default_device() != mx::Device::gpu) {
        throw std::invalid_argument("sampled Flash MTP verification requires Flash-Next or Qwen4 on GPU");
    }
    const size_t word_count = (static_cast<size_t>(vocabulary) + 31u) / 32u;

    std::vector<size_t> active;
    active.reserve(width);
    for (size_t n = 0; n < width; ++n) {
        const auto& lane = lanes[n];
        if (lane.max_rows < 2) {
            throw std::invalid_argument("Flash MTP verification needs room for two rows");
        }
        if (!std::isfinite(lane.sample.temperature) || !(lane.sample.temperature > 0.0f) ||
            !std::isfinite(lane.sample.presence_penalty)) {
            throw std::invalid_argument("sampled MTP verification requires finite sampling parameters");
        }
        if ((lane.sample.flags & sampling::flag_mask) != 0) {
            throw std::invalid_argument("batched sampled MTP verification does not support external masks");
        }
        if (!lane.session || &lane.session->model != &model ||
            std::any_of(lanes.begin(), lanes.begin() + n,
                        [&](const SampledMtpLane& earlier) { return earlier.session == lane.session; })) {
            throw std::invalid_argument("invalid or repeated Flash MTP batch session");
        }
        auto& head_opt = lane.session->flash_mtp;
        if (!head_opt || !head_opt->valid || !head_opt->pending || !head_opt->consumed) {
            throw std::logic_error("Flash MTP verification needs a drafted session");
        }
        if (head_opt->pending_position + 1 != lane.position) {
            throw std::invalid_argument("MTP verification position does not follow the head");
        }
        if (lane.tok0 >= static_cast<uint32_t>(vocabulary) ||
            lane.draft1 >= static_cast<uint32_t>(vocabulary)) {
            throw std::invalid_argument("MTP verification token exceeds the vocabulary");
        }
        const bool has_seen =
            (lane.sample.flags & sampling::flag_seen) != 0 && lane.sample.presence_penalty != 0.0f;
        if (has_seen && (!lane.seen0 || lane.seen0_words != word_count)) {
            throw std::invalid_argument("sampling seen bitmap has the wrong number of words");
        }
        if (!head_opt->sampled_draft || head_opt->sampled_draft->token != lane.draft1 ||
            head_opt->sampled_draft->abs_pos != lane.sample.abs_pos) {
            head_opt->invalidate();
            results[n] = {{}, 0, UINT32_MAX};
            continue;
        }
        if (lane.session->flash_dflash2) {
            lane.session->flash_dflash2->invalidate();
        }
        active.push_back(n);
    }
    if (active.empty()) {
        return;
    }
    if (active.size() == 1) {
        const auto& lane = lanes[active[0]];
        const bool has_seen =
            (lane.sample.flags & sampling::flag_seen) != 0 && lane.sample.presence_penalty != 0.0f;
        const std::span<const uint32_t> seen_span{lane.seen0, has_seen ? lane.seen0_words : 0};
        const auto fused_before = flash_decode_moe::counts.layers;
        verify_flash_mtp2_sampled(*lane.session, lane.tok0, lane.draft1, lane.position, lane.max_rows,
                                  lane.sample, seen_span, results[active[0]], nullptr);
        flash_batch_counts.fused_moe_layers_by_width[1] +=
            flash_decode_moe::counts.layers - fused_before;
        ++mtp_batch_steps_by_width[1];
        return;
    }

    const size_t active_width = active.size();
    const int rows = static_cast<int>(2 * active_width);
    std::array<uint32_t, 2 * max_lanes> ids{};
    std::vector<int32_t> position_rows;
    position_rows.reserve(6 * active_width);
    std::vector<Array> q_probs;
    q_probs.reserve(active_width);
    using TrunkMark = decltype(lanes.front().session->capture_trunk());
    std::vector<TrunkMark> before_trunk;
    before_trunk.reserve(active_width);
    for (size_t a = 0; a < active_width; ++a) {
        const auto& lane = lanes[active[a]];
        ids[2 * a] = lane.tok0;
        ids[2 * a + 1] = lane.draft1;
        position_rows.insert(position_rows.end(), 3, lane.position);
        position_rows.insert(position_rows.end(), 3, lane.position + 1);
        q_probs.push_back(lane.session->flash_mtp->sampled_draft->q_probs);
        before_trunk.push_back(lane.session->capture_trunk());
    }

    const auto& w = model.weights;
    const bool use_fast_weights = !precision::detail::active ||
        (precision::current().effective() & precision::w_mask) != 0;
    std::optional<DecodeHotWeightsScope> hot(std::in_place, w, true, rows, use_fast_weights);
    auto x = embedding(w, {ids.data(), static_cast<size_t>(rows)}, {}, embedding_name, streams);
    if (x.dtype() != mx::bfloat16) {
        throw std::runtime_error("Flash MTP verification requires BF16 activations");
    }
    const int layers = static_cast<int>(model.layers.size());
    for (int i = 0; i < layers; ++i) {
        if (model.layers[i].has_ple) {
            if (const auto& src = model.ple_source(static_cast<size_t>(i)); src && src.prefetch) {
                for (size_t a = 0; a < active_width; ++a) {
                    ple_detail::prefetch(w, model.layers[i].prefix, {ids.data() + 2 * a, 2},
                                         model.eos, lanes[active[a]].session->layers[i].ple, src);
                }
            }
        }
    }
    const auto* moe_setting = std::getenv("VESPERFORGE_FLASH_DECODE_MOE");
    const bool fuse_moe = !moe_setting || std::string_view(moe_setting) == "1";
    const bool hc_v2 = flash_hc_v2::enabled(model.scoped_batch_defaults);
    const bool hc_cross = hc_v2 && flash_hc_v2::cross_write_enabled(model.scoped_batch_defaults);
    const auto* eager_setting = std::getenv("VESPERFORGE_FLASH_DECODE_ASYNC");
    const bool eager = !eager_setting || std::string_view(eager_setting) == "1";
    const int eager_stride = eager ? flash_decode_eval::eager_stride_from_env(rows) : 0;
    HcResidual hc_residual;
    flash_decode_eval::Pending pending(layers, false);
    std::vector<std::optional<transaction::AttentionMark>> after_first(layers * active_width);
    std::vector<std::optional<transaction::PleMark>> ple_after_first(layers * active_width);
    using attention_detail::projection_row;
    const auto pair_rows = [](const Array& a, int n) {
        return mx::slice(a, {2 * n, 0}, {2 * n + 2, a.shape(1)});
    };

    for (int i = 0; i < layers; ++i) {
        const auto& layer = model.layers[i];
        const auto& prefix = layer.prefix;
        if (layer.has_ple) {
            flush_hc_residual(x, hc_residual);
            const auto ple_prefix = prefix + ".ple.";
            const auto embedding_prefix = ple_prefix + "ple_embedding";
            const auto& ple_src = model.ple_source(static_cast<size_t>(i));
            bool batched_applied = false;
            if (ple_detail::verify_batch_single_pass_enabled()) {
                std::array<PleCache*, max_lanes> ple_caches{};
                for (size_t a = 0; a < active_width; ++a) {
                    ple_caches[a] = &lanes[active[a]].session->layers[i].ple;
                }
                if (auto batch = ple_detail::prepare_verify_batch(
                        w, ple_prefix, {ids.data(), static_cast<size_t>(rows)}, 2, model.eos,
                        std::span<PleCache* const>(ple_caches.data(), active_width), ple_src)) {
                    const auto keys = w.linear(batch->embedded, ple_prefix + "key_proj", true);
                    const auto values = w.linear(batch->embedded, ple_prefix + "value_proj", true);
                    if (auto fused = ple_detail::apply_verify_batch_single_pass(
                            w, ple_prefix, x, keys, values,
                            std::span<PleCache* const>(ple_caches.data(), active_width), 2,
                            batch->token_histories, true,
                            [&](int lane, int, const PleCache& cache) {
                                ple_after_first[i * active_width + static_cast<size_t>(lane)] =
                                    transaction::capture(cache);
                            })) {
                        x = std::move(*fused);
                        batched_applied = true;
                    } else {
                        std::vector<Array> outs;
                        outs.reserve(static_cast<size_t>(rows));
                        for (size_t a = 0; a < active_width; ++a) {
                            auto& state = lanes[active[a]].session->layers[i];
                            const int r = static_cast<int>(2 * a);
                            outs.push_back(ple_detail::apply(
                                w, ple_prefix, projection_row(x, r), projection_row(keys, r),
                                projection_row(values, r), state.ple, batch->token_histories[a][0]));
                            ple_after_first[i * active_width + a] = transaction::capture(state.ple);
                            outs.push_back(ple_detail::apply(
                                w, ple_prefix, projection_row(x, r + 1), projection_row(keys, r + 1),
                                projection_row(values, r + 1), state.ple, batch->token_histories[a][1]));
                        }
                        x = x + mx::concatenate(std::move(outs), 0);
                        batched_applied = true;
                    }
                }
            }
            if (!batched_applied) {
                std::vector<ple_detail::Step> firsts, seconds;
                std::vector<Array> embedded;
                for (size_t a = 0; a < active_width; ++a) {
                    auto& state = lanes[active[a]].session->layers[i];
                    const uint32_t* pair = ids.data() + 2 * a;
                    ple_detail::ensure_hash_tables(w, embedding_prefix, model.eos, state.ple, ple_src);
                    const auto history = state.ple.token_history;
                    ple_detail::Step first{Array(0.0f), history};
                    ple_detail::Step second{Array(0.0f), history};
                    if (ple_src || ple_detail::can_pack_pair(w, embedding_prefix, state.ple)) {
                        auto both = ple_detail::prepare(w, ple_prefix, {pair, 2}, model.eos, state.ple,
                                                        ple_src, true);
                        first.token_history = {history[1], pair[0]};
                        second.token_history = both.token_history;
                        embedded.push_back(std::move(both.embedded));
                        ++ple_pair_gathers;
                    } else {
                        first = ple_detail::prepare(w, ple_prefix, {pair, 1}, model.eos, state.ple, ple_src, true);
                        state.ple.token_history = first.token_history;
                        second = ple_detail::prepare(w, ple_prefix, {pair + 1, 1}, model.eos, state.ple,
                                                     ple_src, true);
                        embedded.push_back(mx::concatenate({first.embedded, second.embedded}, 0));
                    }
                    state.ple.token_history = history;
                    firsts.push_back(std::move(first));
                    seconds.push_back(std::move(second));
                }
                auto all = mx::concatenate(std::move(embedded), 0);
                const auto keys = w.linear(all, ple_prefix + "key_proj", true);
                const auto values = w.linear(all, ple_prefix + "value_proj", true);
                std::vector<Array> outs;
                for (size_t a = 0; a < active_width; ++a) {
                    auto& state = lanes[active[a]].session->layers[i];
                    const int r = static_cast<int>(2 * a);
                    outs.push_back(ple_detail::apply(w, ple_prefix, projection_row(x, r), projection_row(keys, r),
                                                     projection_row(values, r), state.ple, firsts[a].token_history));
                    ple_after_first[i * active_width + a] = transaction::capture(state.ple);
                    outs.push_back(ple_detail::apply(w, ple_prefix, projection_row(x, r + 1),
                                                     projection_row(keys, r + 1), projection_row(values, r + 1),
                                                     state.ple, seconds[a].token_history));
                }
                x = x + mx::concatenate(std::move(outs), 0);
            }
        }
        const auto attn = [&](const Array& mixed) {
            std::vector<Array> outs;
            if (layer.linear) {
                const auto name = prefix + ".linear_attn";
                const auto projected = attention_detail::delta_inputs(w, name, mixed, true);
                const bool fused = gdn::decode_enabled();
                std::array<AttentionCache*, max_lanes> caches{};
                for (size_t a = 0; a < active_width; ++a) {
                    caches[a] = &lanes[active[a]].session->layers[i].attention;
                }
                if (auto out_rows = attention_detail::delta_state_rows(
                        w, name, projected, {caches.data(), active_width}, 2,
                        attention_detail::DeltaVariant::FlashNext, fused,
                        [&](int a, int, const AttentionCache& row0) {
                            after_first[i * active_width + static_cast<size_t>(a)] =
                                transaction::capture(row0);
                        })) {
                    return w.linear(*out_rows, name + ".out_proj", true);
                }
                for (size_t a = 0; a < active_width; ++a) {
                    auto& state = lanes[active[a]].session->layers[i];
                    const int r = static_cast<int>(2 * a);
                    outs.push_back(attention_detail::delta_state(
                        w, name, projected.lane(r), state.attention,
                        attention_detail::DeltaVariant::FlashNext, fused));
                    after_first[i * active_width + a] = transaction::capture(state.attention);
                    outs.push_back(attention_detail::delta_state(
                        w, name, projected.lane(r + 1), state.attention,
                        attention_detail::DeltaVariant::FlashNext, fused));
                }
                return w.linear(mx::concatenate(std::move(outs), 0), name + ".out_proj", true);
            }
            const auto name = prefix + ".self_attn";
            const auto inputs = attention_detail::full_inputs(w, name, mixed, true);
            const Array positions(position_rows.data(), {rows, 3}, mx::int32);
            std::array<AttentionCache*, max_lanes> caches{};
            for (size_t a = 0; a < active_width; ++a) {
                caches[a] = &lanes[active[a]].session->layers[i].attention;
            }
            if (auto out = flash_mtp::full_attention_pair_lanes(
                    w, name, inputs, positions, std::span<AttentionCache* const>(caches.data(), active_width),
                    model.rotary, attention_detail::flash_kv_reuse_enabled(),
                    [&](int a, const AttentionCache& cache) {
                        after_first[i * active_width + static_cast<size_t>(a)] =
                            transaction::capture(cache);
                    })) {
                return w.linear(*out, name + ".o_proj", true);
            }
            for (size_t a = 0; a < active_width; ++a) {
                auto& state = lanes[active[a]].session->layers[i];
                const int r = static_cast<int>(2 * a);
                outs.push_back(flash_mtp::full_attention_rows(
                    w, name, inputs.segment(r, 2), pair_rows(positions, static_cast<int>(a)),
                    state.attention, model.rotary, attention_detail::flash_kv_reuse_enabled(),
                    [&](int, const AttentionCache& cache) {
                        after_first[i * active_width + a] = transaction::capture(cache);
                    }));
            }
            return w.linear(mx::concatenate(std::move(outs), 0), name + ".o_proj", true);
        };
        auto& expert_plan = lanes[active[0]].session->layers[i].decode_moe;
        const auto fused_before = flash_decode_moe::counts.layers;
        const auto mlp = [&](const Array& mixed) {
            return moe(model, prefix + ".mlp", mixed, fuse_moe ? &expert_plan : nullptr, true);
        };
        x = hc_layer(w, prefix, x, attn, mlp, hc_v2, true, true, hc_cross ? &hc_residual : nullptr);
        flash_batch_counts.fused_moe_layers_by_width[active_width] +=
            flash_decode_moe::counts.layers - fused_before;
        for (size_t a = 0; a < active_width; ++a) {
            keep_cache_roots(pending, lanes[active[a]].session->layers[i]);
        }
        if (eager && flash_decode_eval::eager_boundary(i, layers, eager_stride)) {
            if (hc_residual) {
                vf::async_eval(x, hc_residual->first, hc_residual->second);
            } else {
                vf::async_eval(x);
            }
        }
    }

    const auto head_rows = hc_residual ? hc_write(x, hc_residual->first, hc_residual->second) : x;
    auto fused_readout = [&]() -> std::optional<flash_hc_v2::Result> {
        if (!hc_v2) {
            return std::nullopt;
        }
        if (!hc_residual) {
            return flash_hc_v2::project(w, mixer_name, x, false);
        }
        const flash_hc_v2::ResidualWrite write{hc_residual->first, hc_residual->second};
        auto output = flash_hc_v2::project(w, mixer_name, x, false, &write);
        if (output) {
            ++hc_cross_writes;
        } else {
            flush_hc_residual(x, hc_residual);
        }
        return output;
    }();
    auto mixed = fused_readout ? fused_readout->mixed
        : hc_mix(w, mixer_name, hc_norm(x, w.get(std::string(mixer_name) + ".hc_norm.weight")), true);
    auto scores = w.linear(mixed, head_name, true);
    if (scores.shape() != mx::Shape{rows, vocabulary}) {
        for (size_t a = 0; a < active_width; ++a) {
            lanes[active[a]].session->restore_trunk(before_trunk[a]);
        }
        throw std::runtime_error("invalid Flash MTP verification logits shape");
    }

    std::vector<sampling::Params> params0_list(active_width);
    std::vector<Array> r0_list;
    r0_list.reserve(active_width);
    for (size_t a = 0; a < active_width; ++a) {
        const auto& lane = lanes[active[a]];
        const bool has_seen =
            (lane.sample.flags & sampling::flag_seen) != 0 && lane.sample.presence_penalty != 0.0f;
        sampling::Params p0 = lane.sample;
        p0.flags &= ~sampling::flag_mask;
        if (!has_seen) {
            p0.flags &= ~sampling::flag_seen;
        }
        params0_list[a] = p0;
        const std::span<const uint32_t> seen0_span{lane.seen0, has_seen ? lane.seen0_words : 0};
        auto row0_scores = mx::slice(scores, {static_cast<int>(2 * a), 0},
                                     {static_cast<int>(2 * a + 1), vocabulary});
        r0_list.push_back(sampling::rejection_verify_row0(
            row0_scores, q_probs[a], lane.draft1, p0, {}, seen0_span));
        pending.keep(r0_list.back());
    }
    pending.eval(scores, head_rows);
    hot.reset();

    const auto rollback_lane = [&](size_t a) {
        auto& session = *lanes[active[a]].session;
        session.restore_trunk(before_trunk[a]);
        session.flash_mtp->invalidate();
        results[active[a]] = {{}, 0, UINT32_MAX};
    };

    std::array<bool, max_lanes> alive{};
    std::array<bool, max_lanes> accepted{};
    std::array<uint32_t, max_lanes> emitted0{};
    std::array<uint32_t, max_lanes> emitted1{};
    std::vector<std::vector<uint32_t>> seen1_bufs(active_width);
    std::vector<size_t> accepted_indices;
    std::vector<Array> r1_list;
    accepted_indices.reserve(active_width);
    r1_list.reserve(active_width);

    for (size_t a = 0; a < active_width; ++a) {
        const auto* r0_words = r0_list[a].data<uint32_t>();
        if (!r0_words[0]) {
            rollback_lane(a);
            continue;
        }
        alive[a] = true;
        emitted0[a] = r0_words[2];
        emitted1[a] = emitted0[a];
        const auto& lane = lanes[active[a]];
        accepted[a] = (r0_words[1] != 0u) && !lane.session->stops(emitted0[a]);
        if (accepted[a]) {
            sampling::Params p1 = params0_list[a];
            p1.abs_pos = lane.sample.abs_pos + 1u;
            const bool has_seen = (p1.flags & sampling::flag_seen) != 0;
            std::span<const uint32_t> seen1_span;
            if (has_seen) {
                seen1_bufs[a].assign(lane.seen0, lane.seen0 + lane.seen0_words);
                if ((lane.draft1 >> 5) < seen1_bufs[a].size()) {
                    seen1_bufs[a][lane.draft1 >> 5] |= 1u << (lane.draft1 & 31u);
                }
                seen1_span = seen1_bufs[a];
            }
            auto row1_scores = mx::slice(scores, {static_cast<int>(2 * a + 1), 0},
                                         {static_cast<int>(2 * a + 2), vocabulary});
            r1_list.push_back(sampling::sample_readout(row1_scores, {&p1, 1}, {}, seen1_span));
            accepted_indices.push_back(a);
        }
    }
    if (!r1_list.empty()) {
        mx::eval(r1_list);
        for (size_t k = 0; k < accepted_indices.size(); ++k) {
            const size_t a = accepted_indices[k];
            const auto* r1_words = r1_list[k].data<uint32_t>();
            if (!r1_words[0]) {
                rollback_lane(a);
                alive[a] = false;
                accepted[a] = false;
                continue;
            }
            emitted1[a] = r1_words[1];
        }
    }

    struct NextDraft {
        size_t active_idx = 0;
        sampling::Params params{};
        std::vector<uint32_t> seen_next;
        transaction::AttentionMark head_before;
        flash_mtp::Stats stats_before{};
    };
    std::vector<flash_mtp::State*> draft_heads;
    std::vector<Array> draft_hidden;
    std::vector<Array> draft_tokens;
    std::vector<NextDraft> draft_meta;
    draft_heads.reserve(active_width);
    draft_hidden.reserve(active_width);
    draft_tokens.reserve(active_width);
    draft_meta.reserve(active_width);

    for (size_t a = 0; a < active_width; ++a) {
        if (!alive[a]) {
            continue;
        }
        const auto& lane = lanes[active[a]];
        auto& session = *lane.session;
        auto& head = *session.flash_mtp;
        auto& result = results[active[a]];
        const bool acc = accepted[a];
        if (!acc) {
            for (int i = 0; i < layers; ++i) {
                if (after_first[i * active_width + a]) {
                    transaction::restore(session.layers[i].attention, *after_first[i * active_width + a]);
                }
                if (ple_after_first[i * active_width + a]) {
                    transaction::restore(session.layers[i].ple, *ple_after_first[i * active_width + a]);
                }
            }
        }
        ++head.stats.verify_steps;
        ++flash_mtp::totals.verify_steps;
        head.sampled_draft.reset();
        const int count = acc ? 2 : 1;
        if (acc) {
            ++head.stats.accepted;
            ++flash_mtp::totals.accepted;
            result.tokens[0] = lane.draft1;
            result.tokens[1] = emitted1[a];
        } else {
            result.tokens[0] = emitted0[a];
            result.tokens[1] = emitted0[a];
        }
        for (int k = 2; k < flash_mtp::max_verify_rows; ++k) {
            result.tokens[k] = result.tokens[count - 1];
        }
        result.count = static_cast<uint32_t>(count);
        head.stats.committed += result.count;
        flash_mtp::totals.committed += result.count;
        head.copy.append(std::span(ids).subspan(2 * a, result.count));
        result.draft = UINT32_MAX;

        const auto lane_rows = pair_rows(head_rows, static_cast<int>(a));
        const int last = count - 1;
        const uint32_t last_emitted = result.tokens[last];
        if (session.stops(last_emitted) || result.count + 1u >= lane.max_rows) {
            if (count == 1) {
                head.pending = flash_mtp::own_row(lane_rows, 0);
                head.pending_position = lane.position;
                head.consumed = false;
            } else {
                head.invalidate();
            }
            continue;
        }

        sampling::Params p_next = params0_list[a];
        p_next.abs_pos = lane.sample.abs_pos + static_cast<uint64_t>(count);
        NextDraft meta{};
        meta.active_idx = a;
        meta.params = p_next;
        meta.head_before = transaction::capture(head.attention);
        meta.stats_before = head.stats;
        if ((p_next.flags & sampling::flag_seen) != 0) {
            meta.seen_next = (count == 2)
                ? std::move(seen1_bufs[a])
                : std::vector<uint32_t>(lane.seen0, lane.seen0 + lane.seen0_words);
            if ((last_emitted >> 5) < meta.seen_next.size()) {
                meta.seen_next[last_emitted >> 5] |= 1u << (last_emitted & 31u);
            }
        }
        draft_heads.push_back(&head);
        draft_hidden.push_back(count == 2 ? lane_rows : flash_mtp::rows(lane_rows, 0, 1));
        draft_tokens.push_back(Array(result.tokens, {count}, mx::uint32));
        draft_meta.push_back(std::move(meta));
    }

    before_trunk.clear();
    after_first.clear();
    ple_after_first.clear();
    ++mtp_batch_steps_by_width[active_width];
    if (draft_heads.empty()) {
        return;
    }

    auto draft_scores = draft_heads.size() == 1
        ? flash_mtp_draft_scores(model, *draft_heads[0], draft_hidden[0], draft_tokens[0])
        : flash_mtp_draft_scores_batch(model, draft_heads, draft_hidden, draft_tokens);
    std::vector<sampling::SampleDraftResult> sampled_drafts;
    sampled_drafts.reserve(draft_heads.size());
    std::vector<Array> roots;
    roots.reserve(draft_heads.size() * 4);
    for (size_t k = 0; k < draft_heads.size(); ++k) {
        const auto& meta = draft_meta[k];
        const std::span<const uint32_t> seen_span =
            (meta.params.flags & sampling::flag_seen) != 0
                ? std::span<const uint32_t>(meta.seen_next)
                : std::span<const uint32_t>{};
        auto row_scores = draft_heads.size() == 1
            ? draft_scores
            : mx::slice(draft_scores, {static_cast<int>(k), 0},
                        {static_cast<int>(k + 1), vocabulary});
        sampled_drafts.push_back(sampling::sample_draft_probs(row_scores, meta.params, {}, seen_span));
        roots.push_back(sampled_drafts.back().readout);
        roots.push_back(sampled_drafts.back().q_probs);
        flash_mtp::retain(roots, *draft_heads[k]);
    }
    mx::eval(std::move(roots));

    for (size_t k = 0; k < draft_heads.size(); ++k) {
        const auto& meta = draft_meta[k];
        const size_t a = meta.active_idx;
        const size_t n = active[a];
        auto& head = *draft_heads[k];
        const auto* next_out = sampled_drafts[k].readout.data<uint32_t>();
        if (!next_out[0]) {
            transaction::restore(head.attention, meta.head_before);
            head.stats = meta.stats_before;
            if (flash_mtp::totals.draft_rows > 0) --flash_mtp::totals.draft_rows;
            if (flash_mtp::totals.drafts > 0) --flash_mtp::totals.drafts;
            head.invalidate();
            continue;
        }
        const uint32_t next_draft = next_out[1];
        const int last = static_cast<int>(results[n].count) - 1;
        const auto lane_rows = pair_rows(head_rows, static_cast<int>(a));
        head.pending = flash_mtp::own_row(lane_rows, last);
        head.pending_position = lanes[n].position + last;
        head.consumed = true;
        head.sampled_draft = flash_mtp::SampledDraft{
            std::move(sampled_drafts[k].q_probs), next_draft, meta.params.abs_pos};
        results[n].draft = next_draft;
    }
}

#include "qwen27_batch_mtp.inl"

void decode_lanes(std::span<const DecodeLane> lanes, std::span<uint32_t> next,
                  std::span<float> margins, bool allow_fast_weights = true,
                  const BatchSampling* sample = nullptr) {
    constexpr size_t max_lanes = MAX_WIDE_DECODE_LANES;
    const auto width = lanes.size();
    if (width < 2 || width > max_lanes || !lanes.front().session) {
        throw std::invalid_argument("Flash batch needs 2 to 8 ready sessions");
    }
    const auto& model = lanes.front().session->model;
    if (model.dense_27b || model.glm || mx::default_device() != mx::Device::gpu) {
        throw std::invalid_argument("batch decode requires Flash-Next on GPU");
    }
    std::array<uint32_t, max_lanes> tokens{};
    for (size_t lane = 0; lane < width; ++lane) {
        const auto& input = lanes[lane];
        if (!input.session || &input.session->model != &model || input.token >= vocabulary ||
            input.position < 0 ||
            std::any_of(lanes.begin(), lanes.begin() + lane, [&](const auto& earlier) {
                return earlier.session == input.session;
            })) {
            throw std::invalid_argument("invalid or repeated Flash batch session");
        }
        tokens[lane] = input.token;
        if (input.session->flash_dflash2) {
            const bool was_valid = input.session->flash_dflash2->valid;
            input.session->flash_dflash2->invalidate();
            if (was_valid && input.session->history_copy) {
                input.session->history_copy->restart(0);
            }
        }
        if (input.session->flash_mtp && input.session->flash_mtp->valid) {
            const auto& head = *input.session->flash_mtp;
            const bool synced = !input.session->fold_suppressed &&
                (input.position == 0 ? !head.pending
                                     : (head.pending && head.pending_position == input.position - 1));
            if (!synced) {
                input.session->flash_mtp->invalidate();
            }
        }
    }

    struct InvalidateMtpOnExit {
        std::span<const DecodeLane> lanes;
        bool armed = false;
        ~InvalidateMtpOnExit() {
            if (!armed) return;
            for (const auto& lane : lanes) {
                if (lane.session) {
                    lane.session->leave_mtp();
                }
            }
        }
    } mtp_guard{lanes, false};
    const auto& w = model.weights;
    const bool use_fast_weights = precision::detail::active
        ? (precision::current().effective() & precision::w_mask) != 0
        : allow_fast_weights;
    const DecodeHotWeightsScope hot(w, true, width, use_fast_weights);
    auto x = embedding(w, {tokens.data(), width}, {}, embedding_name, streams);
    if (x.dtype() != mx::bfloat16) {
        throw std::runtime_error("Flash batch requires BF16 activations");
    }
    const auto* moe_setting = std::getenv("VESPERFORGE_FLASH_DECODE_MOE");
    const bool fuse_moe = !moe_setting || std::string_view(moe_setting) == "1";
    const auto* hoist = std::getenv("VESPERFORGE_FLASH_BATCH_HOIST");
    const bool share_attention = hoist ? std::string_view(hoist) == "1" : model.scoped_batch_defaults;
    const bool exact_lanes = true;
    const bool exact_attention = exact_lanes;
    const bool hc_v2 = flash_hc_v2::enabled(model.scoped_batch_defaults);
    const bool hc_cross = hc_v2 && flash_hc_v2::cross_write_enabled(model.scoped_batch_defaults);
    HcResidual hc_residual;
    const auto* eager_setting = std::getenv("VESPERFORGE_FLASH_DECODE_ASYNC");
    const bool eager = !eager_setting || std::string_view(eager_setting) == "1";
    const int eager_stride = eager ? flash_decode_eval::eager_stride_from_env(static_cast<int>(width)) : 0;
    const int layers = static_cast<int>(model.layers.size());
    for (int i = 0; i < layers; ++i) {
        if (model.layers[i].has_ple) {
            if (const auto& src = model.ple_source(static_cast<size_t>(i)); src && src.prefetch) {
                for (size_t lane = 0; lane < width; ++lane) {
                    ple_detail::prefetch(w, model.layers[i].prefix, {tokens.data() + lane, 1},
                                         model.eos, lanes[lane].session->layers[i].ple, src);
                }
            }
        }
    }
    flash_decode_eval::Pending pending(layers, false);
    const auto map_lanes = [width](const Array& rows, auto&& apply) {
        std::vector<Array> results;
        results.reserve(width);
        for (int i = 0; i < static_cast<int>(width); ++i) {
            results.push_back(apply(i, mx::slice(rows, {i, 0}, {i + 1, rows.shape(1)})));
        }
        return mx::concatenate(std::move(results), 0);
    };

    mtp_guard.armed = true;
    for (int i = 0; i < layers; ++i) {
        const auto& layer = model.layers[i];
        const auto& prefix = layer.prefix;
        std::array<flash_batch_attention::Lane, max_lanes> layer_lanes{};
        if (share_attention) {
            for (size_t lane = 0; lane < width; ++lane) {
                auto& state = lanes[lane].session->layers[i];
                layer_lanes[lane] = {&state.attention, &state.ple, lanes[lane].position};
            }
        }
        const std::span active(layer_lanes.data(), width);
        if (layer.has_ple) {
            flush_hc_residual(x, hc_residual);
        }
        if (layer.has_ple && share_attention) {
            x = x + flash_batch_attention::ple_project(w, prefix, x, {tokens.data(), width},
                                                       model.eos, active,
                                                       model.ple_source(static_cast<size_t>(i)),
                                                       exact_attention);
            if (width < flash_batch_counts.shared_ple_by_width.size()) {
                ++flash_batch_counts.shared_ple_by_width[width];
            }
        } else if (layer.has_ple) {
            const auto& ple_src = model.ple_source(static_cast<size_t>(i));
            x = x + map_lanes(x, [&](size_t lane, const Array& row) {
                auto& state = lanes[lane].session->layers[i];
                return ple(w, prefix, row, {tokens.data() + lane, 1}, model.eos, state.ple, ple_src, true);
            });
        }
        const auto attn = [&](const Array& mixed) {
            if (share_attention) {
                auto& counts = flash_batch_counts;
                if (width < counts.shared_gdn_by_width.size()) {
                    ++(layer.linear ? counts.shared_gdn_by_width : counts.shared_full_by_width)[width];
                    counts.wide_attention_layers_by_width[width] += !exact_attention;
                }
                return flash_batch_attention::project(w, prefix, layer.linear, mixed, active,
                                                      model.rotary, exact_attention);
            }
            return map_lanes(mixed, [&](size_t lane, const Array& row) {
                const int32_t position = lanes[lane].position;
                const int32_t positions[] = {position, position, position};
                auto& state = lanes[lane].session->layers[i];
                return attention(w, prefix, layer.linear, row, Array(positions, {1, 3}, mx::int32),
                                 state.attention, model.rotary, false, true);
            });
        };
        auto& expert_plan = lanes.front().session->layers[i].decode_moe;
        const auto fused_before = flash_decode_moe::counts.layers;
        const auto mlp = [&](const Array& mixed) {
            return moe(model, prefix + ".mlp", mixed, fuse_moe ? &expert_plan : nullptr, exact_lanes);
        };
        x = hc_layer(w, prefix, x, attn, mlp, hc_v2, true, exact_lanes,
                     hc_cross ? &hc_residual : nullptr);
        if (width < flash_batch_counts.shared_layers_by_width.size()) {
            ++flash_batch_counts.shared_layers_by_width[width];
            flash_batch_counts.fused_moe_layers_by_width[width] +=
                flash_decode_moe::counts.layers - fused_before;
        }

        for (const auto& lane : lanes) {
            keep_cache_roots(pending, lane.session->layers[i]);
        }
        if (eager && flash_decode_eval::eager_boundary(i, layers, eager_stride)) {
            if (hc_residual) {
                vf::async_eval(x, hc_residual->first, hc_residual->second);
            } else {
                vf::async_eval(x);
            }
        }
    }

    auto fused_readout = [&]() -> std::optional<flash_hc_v2::Result> {
        if (!hc_v2) {
            return std::nullopt;
        }
        if (!hc_residual) {
            return flash_hc_v2::project(w, mixer_name, x, false);
        }
        const flash_hc_v2::ResidualWrite write{hc_residual->first, hc_residual->second};
        auto output = flash_hc_v2::project(w, mixer_name, x, false, &write);
        if (output) {
            ++hc_cross_writes;
        } else {
            flush_hc_residual(x, hc_residual);
        }
        return output;
    }();
    auto mixed = fused_readout ? fused_readout->mixed
        : hc_mix(w, mixer_name,
                 hc_norm(x, w.get(std::string(mixer_name) + ".hc_norm.weight")), exact_lanes);
    auto scores = w.linear(mixed, head_name, exact_lanes);
    read_batch_scores(scores, next.first(width), margins, [&](const auto&... outputs) {
        pending.eval(outputs...);
    }, vocabulary, "Flash batch", sample);
    const auto lane_ok = [&](size_t lane) {
        if (sample) {
            return sample->ok[lane] != 0;
        }
        const auto& ctx = precision::current();
        if (ctx.health && lane < ctx.health_lanes) {
            return ctx.health[lane].finite != 0;
        }
        return true;
    };
    for (size_t lane = 0; lane < width; ++lane) {
        if (!lane_ok(lane)) {
            lanes[lane].session->leave_mtp();
        }
    }
    if (model.flash_mtp) {
        const bool any_flash_mtp = std::any_of(lanes.begin(), lanes.end(), [](const DecodeLane& lane) {
            return lane.session->flash_mtp && lane.session->flash_mtp->valid;
        });
        if (any_flash_mtp) {
            auto hidden = hc_residual ? hc_write(x, hc_residual->first, hc_residual->second) : x;
            std::vector<FlashFold> folds;
            folds.reserve(width);
            for (size_t lane = 0; lane < width; ++lane) {
                auto& session = *lanes[lane].session;
                if (session.flash_mtp && session.flash_mtp->valid) {
                    folds.push_back({&session,
                                     flash_mtp::rows(hidden, static_cast<int>(lane), static_cast<int>(lane) + 1),
                                     {&tokens[lane], 1},
                                     lanes[lane].position,
                                     true});
                }
            }
            flash_mtp_observe(model, folds, false);
        }
    }
    mtp_guard.armed = false;
    if (width < flash_batch_counts.ticks_by_width.size()) {
        ++flash_batch_counts.ticks_by_width[width];
    }
}

void check_projection(const Weights& weights, const std::string& name, int input, int output,
                      int count = 0, bool allow_iq4_nl = false) {
    if (const auto* head = weights.packed_projection(name)) {
        if (count != 0 || head->k != input || head->n != output) {
            throw std::runtime_error("invalid packed BF16 projection shape for " + name);
        }
        return;
    }
    if (const auto* entry = weights.trellis_linear(name)) {
        if (name == "embed" || name.ends_with(".embed")) {
            throw std::runtime_error("trellis projections cannot serve token lookup for " + name);
        }
        if (name.ends_with(".attn.wo_a") || name.ends_with(".markov_head.head")) {
            throw std::runtime_error("unsupported trellis projection " + name);
        }
        if (count != 0 || entry->k != input || entry->n != output) {
            throw std::runtime_error("invalid trellis projection dimensions for " + name);
        }
        return;
    }
    const auto& w = weights.get(name + ".weight");
    auto shape = count == 0 ? mx::Shape{output, input} : mx::Shape{count, output, input};
    if (weights.is_iq4_nl(name)) {
        if (!allow_iq4_nl || count != 0 || w.dtype() != mx::uint8 || weights.has(name + ".scales") ||
            input <= 0 || input % iq4_nl::block_elements != 0) {
            throw std::runtime_error("invalid IQ4_NL checkpoint tensor for " + name);
        }
        shape.back() = (input / iq4_nl::block_elements) * iq4_nl::block_bytes;
        if (w.shape() != shape) {
            throw std::runtime_error("invalid checkpoint projection shape for " + name);
        }
        return;
    }
    if (weights.has(name + ".scales")) {
        if (w.dtype() != mx::uint32) {
            throw std::runtime_error("invalid packed checkpoint dtype for " + name);
        }
        const auto q = weights.quant(name);
        if (input % q.group_size != 0 || input * q.bits % 32 != 0) {
            throw std::runtime_error("invalid affine quantization geometry for " + name);
        }
        shape.back() = input / q.group_size;
        const auto& scales = weights.get(name + ".scales");
        // Microscaling float modes carry U8 exponent scales and no biases.
        const bool offsets = weights.affine(name)
            ? weights.get(name + ".biases").shape() == shape
            : scales.dtype() == mx::uint8 && !weights.has(name + ".biases");
        if (scales.shape() != shape || !offsets) {
            throw std::runtime_error("invalid affine quantization scale or bias shape for " + name);
        }
        shape.back() = input * q.bits / 32;
    }
    if (w.shape() != shape) {
        throw std::runtime_error("invalid checkpoint projection shape for " + name);
    }
}

void check_hc(const Weights& w, const std::string& prefix, bool combine, const FlashGeometry& g) {
    const int width = g.stream_width();
    check_projection(w, prefix + ".input_mix_weight_down", width, g.hc_lowrank);
    check_projection(w, prefix + ".input_mix_weight_up", g.hc_lowrank, width);
    if (w.get(prefix + ".hc_norm.weight").size() != static_cast<size_t>(width)) {
        throw std::runtime_error("invalid hyper-connection norm shape for " + prefix);
    }
    if (combine) {
        check_projection(w, prefix + ".block_inject_weight", width, g.hc_count);
    }
}

void check_shape(const Weights& w, const std::string& name, const mx::Shape& shape) {
    if (w.get(name).shape() != shape) {
        throw std::runtime_error("invalid checkpoint tensor shape for " + name);
    }
}

// Dense 27B keeps its fixed geometry (GDN 16/48, 24 query and 4 K/V heads); Flash models
// check against their own geometry (80B: GDN 16/48, Q 24 / KV 2; 35B-A3B: 16/32, 16 / 2).
void check_attention(const Weights& w, const Layer& layer, int width, bool dense_27b,
                     const FlashGeometry& g = FlashGeometry{}) {
    using namespace attention_detail;
    if (layer.linear) {
        const int key_heads = dense_27b ? gdn_key_heads : g.linear_k_heads;
        const int value_heads = dense_27b ? gdn_value_heads : g.linear_v_heads;
        const int key_width = key_heads * gdn_head_dim;
        const int value_width = value_heads * gdn_head_dim;
        const int conv_channels = 2 * key_width + value_width;
        const auto name = layer.prefix + ".linear_attn";
        check_projection(w, name + ".in_proj_qkv", width, conv_channels);
        check_projection(w, name + ".in_proj_z", width, value_width);
        check_projection(w, name + ".in_proj_a", width, value_heads);
        check_projection(w, name + ".in_proj_b", width, value_heads);
        check_projection(w, name + ".out_proj", value_width, width);
        check_shape(w, name + ".conv1d.weight", {conv_channels, conv_width, 1});
        check_shape(w, name + ".A_log", {value_heads});
        check_shape(w, name + ".dt_bias", {value_heads});
        check_shape(w, name + ".norm.weight", {gdn_head_dim});
        return;
    }
    const auto name = layer.prefix + ".self_attn";
    const int q_heads = dense_27b ? full_heads : g.q_heads;
    check_projection(w, name + ".q_proj", width, 2 * q_heads * full_head_dim);
    const int kv_width = (dense_27b ? qwen35::kv_heads : g.kv_heads) * full_head_dim;
    check_projection(w, name + ".k_proj", width, kv_width);
    check_projection(w, name + ".v_proj", width, kv_width);
    check_projection(w, name + ".o_proj", q_heads * full_head_dim, width);
    check_shape(w, name + ".q_norm.weight", {full_head_dim});
    check_shape(w, name + ".k_norm.weight", {full_head_dim});
    if (dense_27b) {
        return;
    }
    const auto index = name + ".indexer";
    check_projection(w, index + ".index_qk_proj", width, (index_heads + 1) * index_head_dim);
    check_shape(w, index + ".q_layernorm.weight", {index_head_dim});
    check_shape(w, index + ".k_layernorm.weight", {index_head_dim});
}

void check_ple(const Weights& w, const std::string& layer, const ple_detail::MappedSource& source,
               const FlashGeometry& g) {
    const auto prefix = layer + ".ple.";
    const int hidden = g.hidden_size;
    const int width = g.stream_width();
    if (ple_detail::heads * g.ple_head_width != hidden) {
        throw std::runtime_error("PLE heads do not span the hidden width");
    }
    check_projection(w, prefix + "key_proj", hidden, width);
    check_projection(w, prefix + "value_proj", hidden, hidden);
    for (auto name : {"norm_key.weight", "norm_query.weight", "norm_conv.weight"}) {
        check_shape(w, prefix + name, {width});
    }
    check_shape(w, prefix + "conv1d.weight", {width, 4, 1});
    const auto ngram = prefix + "ple_embedding";
    const auto hash = ple_detail::read_hash_tables(w, ngram, source.shard_rows);
    if (source) {
        if (source.shard_rows != static_cast<size_t>(hash.shard_rows)) {
            throw std::runtime_error("invalid mapped PLE row count");
        }
        return;
    }
    for (int shard = 0; shard < ple_detail::shards; ++shard) {
        check_projection(w, ngram + ".ngram_embedding.shards." + std::to_string(shard),
                         g.ple_head_width, hash.shard_rows, 0, true);
    }
}

void check_mtp(Model& model) {
    const auto& w = model.weights;
    const auto& layout = qwen27_mtp::qwen27;
    const int width = layout.hidden;
    const std::string root(layout.root);
    const std::string layer(layout.layer);
    for (const auto* leaf : {".pre_fc_norm_embedding.weight", ".pre_fc_norm_hidden.weight", ".norm.weight"}) {
        check_shape(w, root + leaf, {width});
    }
    check_projection(w, root + ".fc", 2 * width, width);
    check_shape(w, layer + ".input_layernorm.weight", {width});
    check_shape(w, layer + ".post_attention_layernorm.weight", {width});
    check_attention(w, Layer{layer, false, false}, width, true);
    const int intermediate = qwen35::intermediate_size;
    check_projection(w, layer + ".mlp.gate_proj", width, intermediate);
    check_projection(w, layer + ".mlp.up_proj", width, intermediate);
    check_projection(w, layer + ".mlp.down_proj", intermediate, width);
    model.mtp_norm_repairs = qwen27_mtp::repair_head_norms(model.weights, layout, model.layers.size());
}

void check_flash_moe(const Weights& w, const std::string& prefix, int expert_count,
                     const FlashGeometry& g) {
    const int hidden = g.hidden_size;
    const int inner = g.moe_intermediate;
    check_projection(w, prefix + ".mlp.gate", hidden, expert_count);
    const auto routed = prefix + ".mlp.switch_mlp";
    check_projection(w, routed + ".gate_proj", hidden, inner, expert_count);
    check_projection(w, routed + ".up_proj", hidden, inner, expert_count);
    check_projection(w, routed + ".down_proj", inner, hidden, expert_count);
    const auto shared = prefix + ".mlp.shared_expert";
    const auto& down = w.get(shared + ".down_proj.weight");
    const int width = w.has(shared + ".down_proj.scales")
        ? w.get(shared + ".down_proj.scales").shape(-1) * w.quant(shared + ".down_proj").group_size
        : down.shape(-1);
    check_projection(w, shared + ".gate_proj", hidden, width);
    check_projection(w, shared + ".up_proj", hidden, width);
    check_projection(w, shared + ".down_proj", width, hidden);
    check_projection(w, prefix + ".mlp.shared_expert_gate", hidden, 1);
}

// Every rotated bank must be one of `banks`, the routed expert banks of the trunk and of the
// loaded MTP head, and every mask must match the input width of its projection. A rotated
// projection has no hot weight overlay, which would read the unrotated input. The rotation
// kernel of each block size runs once at load on a fixed input and must equal the host transform.
void check_oqh_banks(const Weights& w, const std::unordered_set<std::string>& banks) {
    std::array<bool, 3> checked{};
    for (const auto& [bank, rotation] : w.oqh->banks) {
        if (!banks.contains(bank)) {
            throw std::runtime_error("rotated bank " + bank + " is not a routed expert bank of this model");
        }
        // DeepSeek banks name gate, up and down w1, w3 and w2.
        const bool experts = bank.ends_with(".ffn.experts");
        for (const auto& [projection, mask] : {std::pair{experts ? ".w1" : ".gate_proj", rotation.gate},
                                               std::pair{experts ? ".w3" : ".up_proj", rotation.up},
                                               std::pair{experts ? ".w2" : ".down_proj", rotation.down}}) {
            if (!mask) {
                continue;
            }
            const auto name = bank + projection;
            if (!w.has(name + ".weight") || !w.has(name + ".scales")) {
                throw std::runtime_error("rotated projection " + name + " is not loaded");
            }
            if (!w.affine(name)) {
                throw std::runtime_error("rotated projection " + name + " is not affine");
            }
            if (w.has(name + ".fast.weight")) {
                throw std::runtime_error("rotated projection " + name + " has a hot weight overlay");
            }
            const auto& packed = w.get(name + ".weight");
            const int bits = w.quant(name).bits;
            if (packed.ndim() != 3 || packed.dtype() != mx::uint32 || packed.shape(2) * 32 / bits != mask->cols) {
                throw std::runtime_error("rotation signs of " + name + " do not match its input width");
            }
            auto& done = checked[mask->block == 256 ? 2 : mask->block == 128 ? 1 : 0];
            if (!done && mx::default_device() == mx::Device::gpu) {
                done = true;
                if (!oqh::self_check(*mask)) {
                    throw std::runtime_error("the rotation kernel differs from the host transform");
                }
            }
        }
    }
}

void check_oqh(const Model& model) {
    std::unordered_set<std::string> banks;
    for (const auto& layer : model.layers) {
        banks.insert(layer.prefix + ".mlp.switch_mlp");
    }
    if (model.flash_mtp) {
        banks.insert(model.flash_mtp->layer + ".mlp.switch_mlp");
    }
    check_oqh_banks(model.weights, banks);
}

// The routed banks of GLM layers 3 to 44, and of the NextN layer 45 when it loads. The
// NextN aliases must already carry the canonical prefix.
void check_glm_oqh(const Model& model) {
    std::unordered_set<std::string> banks;
    for (int layer = 3; layer < glm53::layers; ++layer) {
        banks.insert(glm53::layer_name(layer) + ".mlp.switch_mlp");
    }
    if (model.mtp_requested) {
        banks.insert(glm53::layer_name(glm53::layers) + ".mlp.switch_mlp");
    }
    check_oqh_banks(model.weights, banks);
}

// The routed banks of the DeepSeek trunk layers, and of the DSpark stages when they load.
void check_deepseek_oqh(const dsv41::Model& deepseek) {
    const auto& cfg = deepseek.config;
    std::unordered_set<std::string> banks;
    for (int layer = 0; layer < cfg.num_layers; ++layer) {
        banks.insert(deepseek.layer_key(layer) + ".ffn.experts");
    }
    if (cfg.has_dspark()) {
        for (int stage = 0; stage < cfg.dspark_num_stages; ++stage) {
            banks.insert(deepseek.key("mtp." + std::to_string(stage)) + ".ffn.experts");
        }
    }
    check_oqh_banks(deepseek.weights, banks);
}

void check_deepseek_indexer(const dsv41::Model& deepseek, int layer, const std::string& attn) {
    const auto& cfg = deepseek.config;
    if (cfg.is_index_source(layer)) {
        check_projection(deepseek.weights, attn + ".indexer.wq_b",
                         cfg.q_lora_rank, cfg.index_n_heads * cfg.index_head_dim);
    }
    if (cfg.is_kv_source(layer)) {
        check_projection(deepseek.weights, attn + ".indexer.wk", cfg.head_dim, cfg.index_head_dim);
    }
}


void check_flash_mtp(Model& model) {
    const auto& w = model.weights;
    const int top_k = model.flash_mtp_top_k > 0 ? model.flash_mtp_top_k : model.top_k;
    auto layout = flash_mtp::resolve(w, top_k);
    if (!layout) {
        throw std::runtime_error("the checkpoint has no Flash MTP head (mtp.fc_embedding)");
    }
    // The head MoE runs through the trunk's router and kernels (512 or 256 experts).
    const auto& g = model.flash_geom;
    if (model.flash_mtp_experts != g.experts || top_k < 1 || top_k > g.experts) {
        throw std::runtime_error("unsupported Flash MTP expert configuration");
    }
    check_shape(w, layout->root + ".pre_fc_norm_embedding.weight", {g.hidden_size});
    check_shape(w, layout->root + ".pre_fc_norm_hidden.weight", {g.stream_width()});
    check_projection(w, layout->root + ".fc_embedding", g.hidden_size, g.hidden_size);
    check_projection(w, layout->root + ".fc_hidden", g.hidden_size, g.hidden_size);
    check_hc(w, layout->mixer, false, g);
    check_hc(w, layout->layer + ".attn_hyper_connection", true, g);
    check_hc(w, layout->layer + ".mlp_hyper_connection", true, g);
    check_attention(w, Layer{layout->layer, false, false}, g.hidden_size, false, g);
    check_flash_moe(w, layout->layer, model.flash_mtp_experts, g);
    layout->draft_head = flash_mtp::build_draft_head(w, head_name, model.flash_draft_head_allowed, g.hidden_size);
    layout->shortlist = !layout->draft_head && flash_mtp::shortlist_weights(w, head_name);
    model.flash_mtp = std::move(layout);
}

// The scratch attention cache of a warmup starts one block past the dense limit, so every QSA row
// takes its sparse route, and holds the widest verify step.
constexpr int flash_warmup_past = flash_mtp::pair_dense_limit + 1;
constexpr int flash_warmup_capacity = flash_warmup_past + flash_mtp::max_verify_rows;

AttentionCache flash_warmup_attention(const FlashGeometry& geom) {
    using namespace attention_detail;
    AttentionCache cache;
    cache.keys = mx::zeros({geom.kv_heads, flash_warmup_capacity, geom.head_dim}, mx::bfloat16);
    cache.values = mx::zeros(cache.keys->shape(), mx::bfloat16);
    cache.kv_length = flash_warmup_past;
    cache.max_capacity = flash_warmup_capacity;
    cache.index_keys = mx::zeros({flash_warmup_capacity / block_size, index_head_dim}, mx::bfloat16);
    cache.index_bank_rows = flash_warmup_past / block_size;
    return cache;
}

precision::Context flash_warmup_context(const Model& model) {
    precision::Context context;
    context.phase = precision::Phase::decode;
    context.routing = model.routing;
    context.default_row_exact_qmv = true;
    return context;
}

// Build the head draft of `lanes` sessions that each committed `lane_rows` rows. A head without a
// shortlist ignores `tier`.
Array flash_draft_warmup(const Model& model, int lanes, int lane_rows, flash_mtp::DraftTier tier) {
    const precision::Scope route(flash_warmup_context(model));
    const auto hidden = mx::zeros({lane_rows, model.flash_geom.stream_width()}, mx::bfloat16);
    const auto tokens = mx::zeros({lane_rows}, mx::uint32);
    std::array heads{flash_mtp::State(flash_warmup_capacity), flash_mtp::State(flash_warmup_capacity),
                     flash_mtp::State(flash_warmup_capacity), flash_mtp::State(flash_warmup_capacity)};
    std::array<flash_mtp::State*, 4> refs;
    for (int n = 0; n < lanes; ++n) {
        heads[n].attention = flash_warmup_attention(model.flash_geom);
        refs[n] = &heads[n];
    }
    if (lanes == 1) {
        return flash_mtp_draft_token(model, heads[0], hidden, tokens, tier);
    }
    const std::array inputs{hidden, hidden, hidden, hidden};
    const std::array token_rows{tokens, tokens, tokens, tokens};
    const std::array tiers{tier, tier, tier, tier};
    return flash_mtp_draft_tokens(model, std::span(refs).first(lanes), std::span(inputs).first(lanes),
                                  std::span(token_rows).first(lanes), std::span(tiers).first(lanes));
}

// Build the actual decode graphs on synthetic state: `lanes` sessions of `lane_rows` rows each
// (1 for a decode step, 2 for a verify pair, 4, 6 or 8 for the copy rows of one session).
// Every layer calls the entry point that the request path of that shape calls. Checkpoint
// weights determine quantization and kernel specializations, while the scratch caches own all
// writes.
std::vector<Array> flash_decode_warmup(const Model& model, int lanes, int lane_rows) {
    using namespace attention_detail;
    const auto& w = model.weights;
    const auto& geom = model.flash_geom;
    const int rows = lanes * lane_rows;
    if (lanes < 1 || lanes > 4 || lane_rows < 1 || rows > flash_mtp::max_verify_rows ||
        (lanes > 1 && lane_rows > 2)) {
        throw std::invalid_argument("Flash decode warmup takes 1 to 4 lanes of 1 or 2 rows, or 1 lane of 8");
    }
    const bool verification = lane_rows > 1;
    const bool exact = rows > 1;
    const bool hc = flash_hc_v2::enabled(model.scoped_batch_defaults);
    const bool cross = hc && flash_hc_v2::cross_write_enabled(model.scoped_batch_defaults);
    const bool reuse = flash_kv_reuse_enabled();
    constexpr int past = flash_warmup_past;
    const auto dtype = mx::bfloat16;

    const auto scratch_delta = [&] {
        AttentionCache cache;
        cache.conv_tail = mx::zeros({gdn::conv_width - 1, gdn::channels_for(geom.linear_v_heads)}, dtype);
        cache.recurrent = mx::zeros(gdn::recurrent_shape(geom.linear_v_heads), mx::float32);
        return cache;
    };

    std::array<uint32_t, flash_mtp::max_verify_rows> ids{};
    auto x = embedding(w, std::span<const uint32_t>(ids.data(), rows), {}, embedding_name, streams);
    if (x.dtype() != dtype) {
        return {};
    }
    const precision::Scope route(flash_warmup_context(model));
    std::optional<DecodeHotWeightsScope> hot(std::in_place, w, true, rows, true);
    std::vector<Array> roots;
    HcResidual carry;
    std::array<bool, 2> seen{};
    bool ple_seen = false;
    struct MoeSig {
        int gu_bits, gu_group, down_bits, down_group;
        int shared_group, selector_group, shared_bits, shared_down_bits, shared_down_group, selector_bits;
        bool rotated_gate, rotated_down, fuse_shared, dense_selector;
        bool operator==(const MoeSig&) const = default;
    };
    std::vector<MoeSig> seen_moe;
    const auto moe_sig = [&](const std::string& mlp) -> MoeSig {
        const auto routed = mlp + ".switch_mlp";
        const auto* rot = model.weights.rotation(routed);
        const bool shared_in = !rot || rot->up == rot->gate;
        if (const auto plan = flash_decode_moe::make_plan(w, mlp, false)) {
            return {plan->gu_bits, plan->gu_group, plan->down_bits, plan->down_group,
                    plan->shared_group, plan->selector_group, plan->shared_bits,
                    plan->shared_down_bits, plan->shared_down_group, plan->selector_bits,
                    rot && rot->gate && shared_in, rot && rot->down && shared_in,
                    plan->fuse_shared(), plan->dense_selector.has_value()};
        }
        const auto gq = w.quant(routed + ".gate_proj");
        const auto dq = w.quant(routed + ".down_proj");
        return {gq.bits, gq.group_size, dq.bits, dq.group_size, 0, 0, 0, 0, 0, 0,
                rot && rot->gate && shared_in, rot && rot->down && shared_in, false, false};
    };
    for (const auto& layer : model.layers) {
        const auto& prefix = layer.prefix;
        if (layer.has_ple && !ple_seen) {
            ple_seen = true;
            const auto ple_prefix = prefix + ".ple.";
            const auto embedded = mx::zeros({rows, geom.ple_head_width * ple_detail::heads}, dtype);
            const auto keys = w.linear(embedded, ple_prefix + "key_proj", exact);
            const auto values = w.linear(embedded, ple_prefix + "value_proj", exact);
            PleCache ple_cache;
            const auto history = std::array{model.eos, model.eos};
            for (int r = 0; r < rows; ++r) {
                roots.push_back(ple_detail::apply(w, ple_prefix, projection_row(x, r),
                                                projection_row(keys, r), projection_row(values, r),
                                                ple_cache, history));
            }
        }
        const auto sig = moe_sig(prefix + ".mlp");
        const bool new_moe = std::find(seen_moe.begin(), seen_moe.end(), sig) == seen_moe.end();
        if (seen[layer.linear]) {
            if (new_moe) {
                seen_moe.push_back(sig);
                flash_decode_moe::State experts;
                const bool enabled = flash_decode_moe::flag("VESPERFORGE_FLASH_DECODE_MOE", true);
                roots.push_back(moe(model, prefix + ".mlp",
                                    mx::zeros({rows, geom.hidden_size}, dtype),
                                    enabled ? &experts : nullptr, exact));
            }
            continue;
        }
        seen[layer.linear] = true;
        if (new_moe) {
            seen_moe.push_back(sig);
        }
        const auto attend = [&](const Array& input) -> Array {
            std::array<AttentionCache, 4> caches;
            std::array<AttentionCache*, 4> refs;
            std::vector<flash_batch_attention::Lane> batch;
            std::array<int32_t, 3 * flash_mtp::max_verify_rows> positions{};
            for (int n = 0; n < lanes; ++n) {
                caches[n] = layer.linear ? scratch_delta() : flash_warmup_attention(geom);
                refs[n] = &caches[n];
                batch.push_back({&caches[n], nullptr, past});
                for (int r = 0; r < lane_rows; ++r) {
                    std::fill_n(positions.data() + 3 * (n * lane_rows + r), 3, past + r);
                }
            }
            const Array pos(positions.data(), {rows, 3}, mx::int32);
            if (rows == 1) {
                return attention(w, prefix, layer.linear, input, pos, caches[0], model.rotary, true);
            }
            if (!verification) {
                return flash_batch_attention::project(w, prefix, layer.linear, input, batch, model.rotary, exact);
            }
            const auto lane_caches = std::span<AttentionCache* const>(refs.data(), lanes);
            if (layer.linear) {
                const auto name = prefix + ".linear_attn";
                const auto projected = delta_inputs(w, name, input, exact);
                const bool fused = gdn::decode_enabled();
                if (auto all = delta_state_rows(w, name, projected, lane_caches, lane_rows,
                                                DeltaVariant::FlashNext, fused)) {
                    return w.linear(*all, name + ".out_proj", exact);
                }
                std::vector<Array> outputs;
                for (int r = 0; r < rows; ++r) {
                    outputs.push_back(delta_state(w, name, projected.lane(r), caches[r / lane_rows],
                                                  DeltaVariant::FlashNext, fused));
                }
                return w.linear(mx::concatenate(std::move(outputs), 0), name + ".out_proj", exact);
            }
            const auto name = prefix + ".self_attn";
            const auto projected = full_inputs(w, name, input, exact);
            if (lanes > 1) {
                if (auto batched = flash_mtp::full_attention_pair_lanes(
                        w, name, projected, pos, lane_caches, model.rotary, reuse,
                        [](int, const AttentionCache&) {})) {
                    return w.linear(*batched, name + ".o_proj", exact);
                }
            }
            std::vector<Array> outputs;
            for (int n = 0; n < lanes; ++n) {
                outputs.push_back(flash_mtp::full_attention_rows(
                    w, name, projected.segment(n * lane_rows, lane_rows),
                    mx::slice(pos, {n * lane_rows, 0}, {(n + 1) * lane_rows, 3}), caches[n],
                    model.rotary, reuse, [](int, const AttentionCache&) {}));
            }
            return w.linear(mx::concatenate(std::move(outputs), 0), name + ".o_proj", exact);
        };
        flash_decode_moe::State experts;
        const auto feed = [&](const Array& input) {
            const bool enabled = flash_decode_moe::flag("VESPERFORGE_FLASH_DECODE_MOE", true);
            return moe(model, prefix + ".mlp", input, enabled ? &experts : nullptr, exact);
        };
        x = hc_layer(w, prefix, x, attend, feed, hc, exact, exact, cross ? &carry : nullptr);
    }
    auto mixed = [&]() -> std::optional<flash_hc_v2::Result> {
        if (!hc) {
            return std::nullopt;
        }
        if (carry) {
            const flash_hc_v2::ResidualWrite write{carry->first, carry->second};
            return flash_hc_v2::project(w, mixer_name, x, false, &write);
        }
        return flash_hc_v2::project(w, mixer_name, x, false);
    }();
    if (!mixed) {
        flush_hc_residual(x, carry);
    }
    const auto& mixer_norm = w.get(std::string(mixer_name) + ".hc_norm.weight");
    auto scores = w.linear(mixed ? mixed->mixed : hc_mix(w, mixer_name, hc_norm(x, mixer_norm), exact),
                          head_name, exact);
    roots.push_back(scores);
    if (verification && !host_verify_readout()) {
        roots.push_back(verify_readout(scores));
    }

    // The request path drafts on the base weights, after the trunk graph releases the hot ones.
    hot.reset();
    if (model.flash_mtp) {
        roots.push_back(flash_draft_warmup(model, lanes, lane_rows,
                                           lane_rows == 1 ? flash_mtp::DraftTier::a : flash_mtp::DraftTier::b));
    }
    return roots;
}

// The Metal cache is device-wide. Use the caller's thread so selector qualification
// also stays available on the loading thread. Restore its request statistics on exit.
template<class... T>
struct RestoreWarmupCounters {
    std::tuple<T&...> counters;
    std::tuple<T...> previous;
    explicit RestoreWarmupCounters(T&... values) : counters(values...), previous(values...) {}
    ~RestoreWarmupCounters() { counters = previous; }
};

// Compile each union projection and route table specialization once per loaded model.
void prewarm_flash_union_moe(const Model& model) {
    namespace union_moe = flash_decode_moe;
    if (mx::default_device() != mx::Device::gpu ||
        !union_moe::flag("VESPERFORGE_FLASH_UNION_MOE", true)) {
        return;
    }
    const RestoreWarmupCounters restore(union_moe::ds::w2_union_calls, union_moe::ds::w2_compact_calls);
    std::set<std::tuple<int, int, int, int, bool, int>> warmed;
    const int k = model.top_k;
    for (const auto& layer : model.layers) {
        const auto prefix = layer.prefix + ".mlp";
        const auto plan = union_moe::make_routed_plan(model.weights, prefix);
        if (!plan) continue;
        const auto* rotation = model.weights.rotation(prefix + ".switch_mlp");
        const bool same_input = !rotation || rotation->gate == rotation->up;
        for (const auto& route : union_moe::union_routes) {
            if (route.hidden != plan->hidden || route.group != plan->gu_group ||
                route.gate_bits != plan->gu_bits || route.down_bits != plan->down_bits ||
                !union_moe::union_qualified(*plan, k, route.first_row, route.decode)) {
                continue;
            }
            const int last = std::min(route.last_row,
                                      std::max(route.first_row, union_moe::ds::kSmallMaxRows + 1));
            for (int rows = route.first_row; rows <= last; ++rows) {
                const int rows_key = rows <= union_moe::ds::kSmallMaxRows ? rows : 0;
                if (!warmed.emplace(plan->hidden, plan->gu_group, plan->gu_bits, plan->down_bits,
                                    same_input, rows_key).second) {
                    continue;
                }
                const auto x = mx::zeros({rows, plan->hidden}, mx::bfloat16);
                const auto up = x;
                const auto ids = mx::zeros({rows, k}, mx::uint32);
                const auto scores = mx::zeros({rows, k}, mx::bfloat16);
                const auto down = union_moe::affine_union_down(*plan, x, same_input ? x : up, ids, nullptr);
                mx::eval(union_moe::combine_unsorted(down, scores));
                if (rows >= 8 && flash_moe_epilogue::shared_requested()) {
                    const auto shared = mx::zeros({rows, plan->hidden}, mx::bfloat16);
                    const auto selector = mx::zeros({rows, 1}, mx::bfloat16);
                    mx::eval(union_moe::combine_unsorted_add_shared(down, scores, shared, selector));
                }
            }
        }
    }
}

// Compile the multi-row / multi-session GDN decode pipelines for this model's head count
// and rate dtype at load, so the first verify or batched step has no Metal JIT.
void prewarm_gdn_multistep(const Model& model, bool dense_variant) {
    for (const auto& layer : model.layers) {
        if (layer.linear) {
            const auto& rate = model.weights.get(layer.prefix + ".linear_attn.A_log");
            gdn_multistep::prewarm(rate.shape(0), dense_variant, rate.dtype());
            return;
        }
    }
}

void prewarm_qwen27_decode(const Model& model) {
    if (!model.dense_27b || mx::default_device() != mx::Device::gpu) {
        return;
    }
    const RestoreWarmupCounters restore(
        row_exact_qmv::calls, row_exact_qmv::paired_four_calls, row_exact_qmv::register_tile_calls,
        attention_detail::multi_qmv::counts, fast_hot_weight_calls, dense_stock_m4_projection_calls,
        verify_device_readouts, qwen35::qk_norm_rope_kernel_calls,
        qwen35::full_gate_lanes_kernel_calls);
    try {
        precision::Context context;
        context.phase = precision::Phase::decode;
        context.routing = model.routing;
        context.default_row_exact_qmv = true;
        const precision::Scope scope(context);
        const auto& w = model.weights;
        const int hidden = model.width();
        std::vector<Array> roots;
        for (int rows : {2, 4, 6, 8}) {
            const auto x_h = mx::zeros({rows, hidden}, mx::bfloat16);
            bool seen_linear = false, seen_full = false;
            for (const auto& layer : model.layers) {
                if (layer.linear && !seen_linear) {
                    const auto name = layer.prefix + ".linear_attn";
                    roots.push_back(w.linear(x_h, name + ".in_proj_qkv", true));
                    auto z = w.linear(x_h, name + ".in_proj_z", true);
                    roots.push_back(z);
                    roots.push_back(w.linear(x_h, name + ".in_proj_a", true));
                    roots.push_back(w.linear(x_h, name + ".in_proj_b", true));
                    roots.push_back(w.linear(mx::zeros_like(z), name + ".out_proj", true));
                    auto gate = w.linear(x_h, layer.prefix + ".mlp.gate_proj", true);
                    roots.push_back(gate);
                    roots.push_back(w.linear(mx::zeros_like(gate), layer.prefix + ".mlp.down_proj", true));
                    seen_linear = true;
                } else if (!layer.linear && !seen_full) {
                    const auto name = layer.prefix + ".self_attn";
                    auto qg = w.linear(x_h, name + ".q_proj", true);
                    roots.push_back(qg);
                    roots.push_back(w.linear(x_h, name + ".k_proj", true));
                    roots.push_back(w.linear(mx::zeros({rows, qg.shape(1) / 2}, mx::bfloat16),
                                             name + ".o_proj", true));
                    seen_full = true;
                }
                if (seen_linear && seen_full) break;
            }
            auto scores = w.linear(x_h, head_name, true);
            roots.push_back(scores);
            if (model.mtp_requested && !host_verify_readout()) {
                roots.push_back(verify_readout(scores));
            }
        }
        // Mixed checkpoints change formats between layers, so cover each affine format once per row
        // count. The row-exact route serves one or two rows per lane at every exact width and the
        // pair of a single lane. A lane that has no room for a pair decodes one stock row.
        std::set<std::array<int, 6>> projected;
        const auto project = [&](const std::string& name, int rows, bool exact) {
            if (!w.has(name + ".scales") || !w.affine(name)) {
                return;
            }
            const auto params = w.quant(name);
            const auto& scales = w.get(name + ".scales");
            const int inputs = scales.shape(1) * params.group_size;
            if (projected.insert({inputs, scales.shape(0), params.bits, params.group_size, rows, exact}).second) {
                roots.push_back(w.linear(mx::zeros({rows, inputs}, mx::bfloat16), name, exact));
            }
        };
        for (const auto& layer : model.layers) {
            for (const auto* leaf : {".linear_attn.in_proj_qkv", ".linear_attn.in_proj_z",
                                     ".linear_attn.in_proj_a", ".linear_attn.in_proj_b",
                                     ".linear_attn.out_proj", ".self_attn.q_proj", ".self_attn.k_proj",
                                     ".self_attn.v_proj", ".self_attn.o_proj", ".mlp.gate_proj",
                                     ".mlp.up_proj", ".mlp.down_proj"}) {
                project(layer.prefix + leaf, 1, false);
                for (const int rows : {2, 3, 4, 6, 8}) {
                    project(layer.prefix + leaf, rows, true);
                }
            }
        }
        // Three lanes read one row each when they decode or draft.
        project(std::string(head_name), 3, true);
        // Warm fused narrow GDN {in_proj_a, in_proj_b} pipelines (affine rows 2,3,4,6,8 and BF16 rows 1,2,3,4,6,8).
        std::set<std::array<int, 7>> delta_warmed;
        for (const auto& layer : model.layers) {
            if (!layer.linear) {
                continue;
            }
            const auto name = layer.prefix + ".linear_attn";
            const auto pa = name + ".in_proj_a";
            const auto pb = name + ".in_proj_b";
            const bool aff = w.has(pa + ".scales") && w.affine(pa) &&
                             w.has(pb + ".scales") && w.affine(pb);
            const auto qa = aff ? w.quant(pa) : Quant{0, 0};
            const int na = w.get(pa + ".weight").shape(0);
            const int nb = w.get(pb + ".weight").shape(0);
            for (const int rows : {1, 2, 3, 4, 6, 8}) {
                const bool exact = rows > 1;
                if (rows == 1 && aff) {
                    continue;
                }
                if (delta_warmed.insert({hidden, na, nb, aff ? 1 : 0, qa.bits, qa.group_size, rows}).second) {
                    auto d = attention_detail::delta_inputs(
                        w, name, mx::zeros({rows, hidden}, mx::bfloat16), exact);
                    roots.push_back(std::move(d.a));
                    roots.push_back(std::move(d.b));
                }
            }
        }
        // MLX binds positions of one or two rows as constants, which needs its own pipeline.
        const auto full = std::find_if(model.layers.begin(), model.layers.end(),
                                       [](const Layer& layer) { return !layer.linear; });
        if (full != model.layers.end()) {
            auto [q, k] = qwen35::full_qk_norm_rope(
                w, full->prefix + ".self_attn",
                mx::zeros({2, 2 * qwen35::query_width}, mx::bfloat16),
                mx::zeros({2, qwen35::kv_heads * qwen35::head_dim}, mx::bfloat16),
                mx::zeros({2, 3}, mx::int32), model.rotary, false);
            roots.push_back(q);
            roots.push_back(k);
            qwen35::prewarm_full_gate_lanes();
        }
        // An append updates the KV buffer in place, or copies it first while a finished step still
        // holds it. MLX copies buffers below 64 rows, which only a short context limit allocates,
        // with another pipeline. Hold a scratch buffer of each kind to build both.
        const auto kv_row = mx::zeros({qwen35::kv_heads, 1, qwen35::head_dim}, mx::bfloat16);
        for (const int limit : {0, 32}) {
            std::optional<Array> cache;
            qwen35::append_kv(cache, kv_row, 0, limit);
            mx::eval(*cache);
            const Array held = *cache;
            qwen35::append_kv(cache, kv_row, 1, limit);
            mx::eval(*cache);
        }
        if (model.mtp_requested) {
            // One lane folds an accepted pair with the stock two-row projections.
            for (const auto* leaf : {".fc", ".layers.0.self_attn.k_proj", ".layers.0.self_attn.v_proj"}) {
                const auto name = std::string(qwen27_mtp::qwen27.root) + leaf;
                const int inputs = leaf == std::string_view(".fc") ? 2 * hidden : hidden;
                roots.push_back(w.linear(mx::zeros({2, inputs}, mx::bfloat16), name));
            }
            // Two and three lanes draft one row each on the row-exact route.
            const std::string head(head_name);
            const bool shortlist = qwen27_mtp::shortlist_weights(w, head);
            for (const int lanes : {2, 3}) {
                for (const auto* leaf : {".self_attn.q_proj", ".self_attn.o_proj", ".mlp.gate_proj",
                                         ".mlp.up_proj", ".mlp.down_proj"}) {
                    project(std::string(qwen27_mtp::qwen27.layer) + leaf, lanes, true);
                }
                if (shortlist) {
                    for (const int end : {qwen27_mtp::shortlist_a, qwen27_mtp::shortlist_b}) {
                        roots.push_back(qwen27_mtp::shortlist_slice_project(
                            w, head, mx::zeros({lanes, hidden}, mx::bfloat16), 0, end, true, true));
                    }
                }
            }
            if (shortlist) {
                for (const int lanes : {2, 3, 4}) {
                    roots.push_back(qwen27_mtp::shortlist_slice_project(
                        w, head, mx::zeros({lanes, hidden}, mx::bfloat16), qwen27_mtp::shortlist_tail,
                        qwen27_mtp::shortlist_vocab, true, false));
                }
            }
        }
        mx::eval(roots);
        prewarm_gdn_multistep(model, true);
        if (model.mtp_requested) {
            (void)vf::qwen27_pair_sdpa::available();
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "vesperforge: Qwen27 decode prewarm failed: %s\n", error.what());
    }
}

void prewarm_flash_mtp(const Model& model) {
    if (mx::default_device() != mx::Device::gpu ||
        (!model.flash_mtp && !model.scoped_batch_defaults)) {
        return;
    }
    const RestoreWarmupCounters restore(
        row_exact_qmv::calls, row_exact_qmv::paired_four_calls, row_exact_qmv::register_tile_calls,
        attention_detail::multi_qmv::counts, fast_hot_weight_calls, dense_stock_m4_projection_calls,
        flash_decode_moe::counts, flash_decode_moe::router_gemv_calls,
        flash_decode_moe::router_select_calls, flash_decode_moe::router_softmax_calls,
        flash_hc_v2::calls, flash_hc_v2::write_calls, hc_cross_writes, hc_cross_flushes,
        flash_mtp::totals, flash_mtp::pair_lane_layers, flash_mtp::wide_lane_layers,
        flash_batch_qk_prep::dispatches,
        flash_qk_prep::calls, flash_batch_qsa::select_calls, flash_batch_qsa::attention_calls,
        flash_batch_attention::sparse_lane_layers, qsa_indexed_decode::calls,
        qsa_indexed_decode::batch_lane_calls, qsa_singleton::selected_rows, qsa_singleton::pair_rows,
        qsa_singleton::topk_rows, qsa_singleton::bank_updates, qsa_singleton::bank_grows,
        attention_detail::flash_kv_reuse_calls, attention_detail::index_f32_builds,
        attention_detail::index_f32_rows_converted, gdn::decode_calls, qsa_native::counts,
        verify_device_readouts, precision::detail::last_routing, flash_mtp::draft_head_calls);
    struct RestoreAtomicCounter {
        std::atomic<uint64_t>& counter;
        uint64_t saved;
        explicit RestoreAtomicCounter(std::atomic<uint64_t>& c)
            : counter(c), saved(c.load(std::memory_order_relaxed)) {}
        ~RestoreAtomicCounter() { counter.store(saved, std::memory_order_relaxed); }
    };
    const RestoreAtomicCounter restore_gdn_lanes(gdn_out_norm::lanes_calls);
    const RestoreAtomicCounter restore_qsa_lanes(attention_detail::qsa_out_gate_lanes_calls);
    std::array<uint64_t, 9> hc_widths, hc_writes;
    std::copy_n(flash_hc_v2::calls_by_width, hc_widths.size(), hc_widths.begin());
    std::copy_n(flash_hc_v2::writes_by_width, hc_writes.size(), hc_writes.begin());
    try {
        std::vector<Array> roots;
        std::vector<std::pair<int, int>> shapes;
        for (int width = 1; width <= 4; ++width) {
            shapes.emplace_back(width, 1);
            if (model.flash_mtp) {
                shapes.emplace_back(width, 2);
            }
        }
        // One session verifies its copy rows in steps of 4, 6 or 8 rows.
        if (model.flash_mtp && copy_draft_enabled()) {
            for (const int rows : {4, 6, 8}) {
                shapes.emplace_back(1, rows);
            }
        }
        for (const auto& [lanes, lane_rows] : shapes) {
            auto graph = flash_decode_warmup(model, lanes, lane_rows);
            roots.insert(roots.end(), graph.begin(), graph.end());
        }
        if (!roots.empty()) {
            // Greedy decode reads the scores through this reduction, which no graph above builds.
            const auto health = health_arrays(mx::zeros({1, vocabulary}, mx::bfloat16));
            roots.insert(roots.end(), {health.top1, health.margin, health.lse, health.finite, health.argmax});
        }
        if (model.flash_mtp && !roots.empty()) {
            // A step can commit fewer rows than it verifies, and the head folds the committed rows
            // of all lanes together. The graphs above draft from 1, 2, 4, 6 and 8 rows, or from 1
            // and 2 rows without copy rows. They draft from the shortlist, so these read all scores.
            std::vector<int> folds{3, 5, 7};
            if (!copy_draft_enabled()) {
                folds.push_back(4);
            }
            for (const int rows : folds) {
                roots.push_back(flash_draft_warmup(model, 1, rows, flash_mtp::DraftTier::full));
            }
        }
        if (model.flash_mtp && flash_mtp::centered_norm_cohort_enabled()) {
            const auto& weight = model.weights.get(model.flash_mtp->root + ".pre_fc_norm_hidden.weight");
            const int width = model.flash_geom.stream_width();
            if ((width == 8192 || width == 10240)
                && (weight.dtype() == mx::bfloat16 || weight.dtype() == mx::float32)) {
                (void)flash_mtp::centered_norm_cohort_qualified(width, weight.dtype());
            }
        }
        if (model.flash_mtp && copy_draft_enabled()) {
            // A partial verify can copy a live BF16 buffer that the warmup graph donates.
            // Keep both sides of a scratch update live to warm the undonated copy.
            const int width = model.flash_geom.stream_width();
            const int rows = flash_mtp::max_verify_rows;
            auto scratch = mx::reshape(mx::astype(mx::arange(rows * width), mx::bfloat16), {rows, width});
            mx::eval(scratch);
            auto updated = mx::slice_update(scratch, mx::zeros({1, width}, mx::bfloat16),
                                            {0, 0}, {1, width});
            mx::eval(scratch, updated);
        }
        mx::eval(roots);
        prewarm_gdn_multistep(model, false);
        for (const auto& layer : model.layers) {
            if (layer.linear) {
                const auto& norm_w = model.weights.get(layer.prefix + ".linear_attn.norm.weight");
                (void)gdn_out_norm::prewarm_lanes(false, mx::bfloat16, norm_w.dtype());
                break;
            }
        }
        if (model.flash_geom.q_heads == 16 || model.flash_geom.q_heads == 24) {
            (void)attention_detail::prewarm_qsa_out_gate_lanes(model.flash_geom.q_heads);
        }
        if (ple_detail::verify_batch_single_pass_enabled()) {
            for (const auto& layer : model.layers) {
                if (layer.has_ple) {
                    const auto& nk = model.weights.get(layer.prefix + ".ple.norm_key.weight");
                    const int h = static_cast<int>(nk.size()) / streams;
                    (void)ple_detail::verify_batch_single_pass_qualified(h, nk.dtype());
                    break;
                }
            }
        }
        if (ple_detail::cohort_prefill_enabled()) {
            for (const auto& layer : model.layers) {
                if (layer.has_ple) {
                    const auto& nk = model.weights.get(layer.prefix + ".ple.norm_key.weight");
                    const int h = static_cast<int>(nk.size()) / streams;
                    (void)ple_detail::cohort_fused_qualified(h, nk.dtype());
                    break;
                }
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "vesperforge: Flash decode prewarm failed: %s\n", error.what());
    }
    std::copy(hc_widths.begin(), hc_widths.end(), flash_hc_v2::calls_by_width);
    std::copy(hc_writes.begin(), hc_writes.end(), flash_hc_v2::writes_by_width);
}

bool text_name(std::string_view name, bool mtp) {
    return name.starts_with("language_model.model.") || name.starts_with("language_model.lm_head.") ||
           (mtp && flash_mtp::head_tensor(name));
}

template<class Visit>
void visit_recurrent(Session& session, Visit&& visit) {
    if (session.inkling2) {
        const int visits = session.inkling2->config().num_visits();
        for (int cid = 0; cid < visits; ++cid) {
            auto& conv = session.inkling2->sconv_state(cid);
            visit(conv.k_conv);
            visit(conv.v_conv);
            visit(conv.attn_conv);
            visit(conv.mlp_conv);
        }
    }
    if (session.bailing) {
        const auto& config = session.bailing->config();
        for (int layer = 0; layer < config.num_hidden_layers; ++layer) {
            if (config.is_kda_layer(layer)) visit(session.bailing->kda_state(layer).recurrent);
        }
    }
    if (session.nemochonk) {
        for (const auto& gdp : session.nemochonk->gdp_states) {
            if (gdp.s_state) visit(*gdp.s_state);
        }
    }
    for (auto& cache : session.layers) {
        for (auto* state : {&cache.attention.recurrent, &cache.dense.delta.recurrent}) {
            if (*state) {
                visit(**state);
            }
        }
    }
    for (auto& cache : session.glm) {
        if (cache.recurrent) {
            visit(*cache.recurrent);
        }
    }
}

template<class Operation>
int call(char* error, size_t capacity, Operation&& operation) noexcept {
    try {
        operation();
        return 0;
    } catch (const qsa_paged::CellReadError& failure) {
        std::snprintf(error, capacity, "%s", failure.what());
        return -3;
    } catch (const std::exception& failure) {
        std::snprintf(error, capacity, "%s", failure.what());
    } catch (...) {
        std::snprintf(error, capacity, "unknown native text error");
    }
    return 1;
}

template <typename Operation>
int call_cache_load(char* error, size_t capacity, Operation&& operation) noexcept {
    try {
        operation();
        return 0;
    } catch (const std::exception& failure) {
        std::snprintf(error, capacity, "%s", failure.what());
        return vf::gguf::is_corrupt_cache_exception(failure) ? 2 : 1;
    } catch (...) {
        std::snprintf(error, capacity, "unknown native text error");
        return 1;
    }
}

// Per-call precision context. `lanes` is the number of health records the caller provided.
precision::Context call_context(const Model* model, precision::Plan plan, precision::Phase phase,
                                precision::Health* health, size_t lanes, Session* session = nullptr) {
    precision::Context context;
    if (session && session->capture_slot >= 0) {
        context.scores = &session->captured[static_cast<size_t>(session->capture_slot)];
    }
    context.plan = plan;
    context.phase = phase;
    if (model) {
        context.routing = model->routing;
        context.default_row_exact_qmv = !model->glm;
        context.model_generation = model->weights.generation;
    }
    context.health = health;
    context.health_lanes = health ? lanes : 0;
    return context;
}

const Model* lane_model(const DecodeLane* lanes, size_t count) {
    return lanes && count > 0 && lanes[0].session ? &lanes[0].session->model : nullptr;
}

precision::Phase phase_of(uint32_t phase) {
    if (phase > 1) {
        throw std::invalid_argument("invalid precision phase");
    }
    return phase == 0 ? precision::Phase::prefill : precision::Phase::decode;
}

float relative_frobenius_distance(const std::vector<Array>& cand_states, Session& exact) {
    size_t index = 0;
    auto distance = Array(0.0f);
    auto norm = Array(0.0f);
    visit_recurrent(exact, [&](const Array& state) {
        if (index >= cand_states.size() || cand_states[index].shape() != state.shape()) {
            throw std::invalid_argument("state probe layout changed");
        }
        const auto current = mx::astype(state, mx::float32);
        distance = distance + mx::sum(mx::square(mx::astype(cand_states[index], mx::float32) - current));
        norm = norm + mx::sum(mx::square(current));
        ++index;
    });
    if (index != cand_states.size()) {
        throw std::invalid_argument("state probe layout changed");
    }
    auto relative = mx::sqrt(distance / mx::maximum(norm, Array(1e-30f)));
    mx::eval(relative);
    return relative.item<float>();
}
}
}

namespace vf {
namespace {

// Engram inputs of every chunk of a window: each chunk reads its tokens and the three
// tokens before it in the window.
struct CalibEngram {
    std::vector<std::array<int32_t, 3>> history;
    std::array<uint8_t, 3> history_image{0, 0, 0};
    std::vector<DeepSeekEngramLane> lanes;
    std::vector<dsv41::EngramBatchInput> inputs;

    CalibEngram(const Model& model, const dsv41::calib::CalibWindowState& state) {
        if (!model.deepseek_read) {
            return;
        }
        history.reserve(state.chunks.size());
        lanes.reserve(state.chunks.size());
        for (const auto& chunk : state.chunks) {
            std::array<int32_t, 3> before{-1, -1, -1};
            for (int k = 0; k < 3; ++k) {
                const int pos = chunk.start - 3 + k;
                if (pos >= 0) {
                    before[size_t(k)] = state.tokens[size_t(pos)];
                }
            }
            history.push_back(before);
        }
        for (size_t c = 0; c < state.chunks.size(); ++c) {
            const auto& chunk = state.chunks[c];
            lanes.push_back({state.tokens.data() + chunk.start, size_t(chunk.length), history[c].data(),
                             history_image.data()});
        }
        for (const auto& lane : lanes) {
            inputs.push_back(deepseek_engram(model, {&lane, 1}));
        }
    }

    dsv41::calib::EngramForChunk callback() const {
        if (inputs.empty()) {
            return {};
        }
        return [this](size_t c) { return &inputs.at(c); };
    }
};

const dsv41::Model& calib_model(void* handle) {
    auto* model = static_cast<Model*>(handle);
    if (!model || !model->deepseek) {
        throw std::invalid_argument("calibration needs a DeepSeek model");
    }
    return *model->deepseek;
}

}  // namespace
}  // namespace vf

extern "C" {
int vf_glm_model_new(int group_size, int bits, int mode,
                             void** output, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        vf::set_default_device(vf::mx::Device::gpu);
        auto model = std::make_unique<vf::Model>(false, false);
        model->glm.emplace();
        model->glm->generation = model->weights.generation;
        model->weights.defaults = {group_size, bits};
        model->weights.default_mode = vf::quant_mode(mode);
        *output = model.release();
    });
}


void vf_text_flash_batch_defaults(void* model) noexcept {
    static_cast<vf::Model*>(model)->scoped_batch_defaults = true;
}

int vf_text_flash_moe_routes(const void* model, char* output, size_t size,
                             char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        const auto routes = vf::flash_moe_routes(*static_cast<const vf::Model*>(model));
        if (routes.size() >= size) throw std::runtime_error("Flash MoE route summary exceeds buffer");
        std::memcpy(output, routes.c_str(), routes.size() + 1);
    });
}

void vf_flash_moe_route_counts(uint64_t* out) noexcept {
    out[0] = vf::flash_prefill_seg::usage.calls;
    out[1] = vf::flash_decode_moe::counts.layers;
    out[2] = vf::flash_decode_moe::counts.shared_layers;
}

int vf_glm_model_prefill_options(void* handle, bool sort_experts, bool own_conv_tail,
                                 bool verify_conv_tail, int sparse_prefill_tiles,
                                 bool kda_prefill_prework, bool pair_prefill_layers,
                                 char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& model = *static_cast<vf::Model*>(handle);
        if (!model.glm) {
            throw std::runtime_error("GLM prefill options require a GLM model");
        }
        model.glm->sort_prefill = sort_experts;
        model.glm->own_conv_tail = own_conv_tail;
        model.glm->verify_conv_tail = verify_conv_tail;
        if (sparse_prefill_tiles != 1 && sparse_prefill_tiles != 2 && sparse_prefill_tiles != 4) {
            throw std::runtime_error("invalid GLM sparse prefill tile group");
        }
        model.glm->sparse_prefill_tiles = sparse_prefill_tiles;
        model.glm->kda_prefill_prework = kda_prefill_prework;
        model.glm->pair_prefill_layers = pair_prefill_layers;
    });
}

int vf_text_model_new(const uint8_t* plan, size_t layers, uint32_t eos, size_t top_k,
                      bool normalize_top_k, int group_size, int bits, int mode, bool yarn_4x,
                      bool dense_27b,
                      void** output,
                      char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        vf::set_default_device(vf::mx::Device::gpu);
        auto model = std::make_unique<vf::Model>(yarn_4x, dense_27b);
        model->weights.pair_exact_four = true;
        model->eos = eos;
        model->top_k = static_cast<int>(top_k);
        model->normalize_top_k = normalize_top_k;
        model->weights.defaults = {group_size, bits};
        model->weights.default_mode = vf::quant_mode(mode);
        for (size_t i = 0; i < layers; ++i) {
            model->layers.push_back({
                "language_model.model.layers." + std::to_string(i),
                (plan[i] & 1) != 0,
                (plan[i] & 2) != 0,
            });
        }
        *output = model.release();
    });
}

void vf_text_model_set_max_context(void* model, size_t max_context) noexcept {
    static_cast<vf::Model*>(model)->max_context = max_context;
}

void vf_text_model_free(void* model) noexcept {
    delete static_cast<vf::Model*>(model);
}

extern "C" size_t vf_flash_model_hidden_size(const void* handle) noexcept {
    if (!handle) {
        return 0;
    }
    return static_cast<size_t>(static_cast<const vf::Model*>(handle)->width());
}

extern "C" void vf_flash_mtp_draft_head_policy(void* handle, bool allowed) noexcept {
    if (handle) {
        static_cast<vf::Model*>(handle)->flash_draft_head_allowed = allowed;
    }
}

extern "C" void vf_flash_mtp_draft_head_stats(const void* handle, uint64_t* out) noexcept {
    if (!out) {
        return;
    }
    std::fill_n(out, 6, 0);
    if (!handle) {
        return;
    }
    const auto& model = *static_cast<const vf::Model*>(handle);
    if (model.flash_mtp && model.flash_mtp->draft_head) {
        const auto& dh = *model.flash_mtp->draft_head;
        out[0] = 1;
        out[1] = static_cast<uint64_t>(dh.bits);
        out[2] = static_cast<uint64_t>(dh.vocab);
        out[3] = static_cast<uint64_t>(dh.group_size);
        out[4] = dh.bytes;
    }
    out[5] = vf::flash_mtp::draft_head_calls;
}

void vf_glm_set_stream_embedding(void* handle, const void* stream_tables,
                                 vf::glm_mmap_embed::StreamLookup stream_lookup,
                                 bool active) noexcept {
    auto& m = *static_cast<vf::Model*>(handle);
    vf::glm_mmap_embed::Source src;
    src.stream_tables = stream_tables;
    src.stream_lookup = stream_lookup;
    m.glm_embedding_standby = std::move(src);
    if (active) {
        m.glm_embedding = m.glm_embedding_standby;
    }
}

bool vf_text_set_stream_embedding(void* handle, const char* prefix,
                                  int vocab_size, int hidden_size,
                                  int bits, int group_size, bool f16_data,
                                  uint32_t gguf_encoding, int raw_row_bytes,
                                  const void* stream_tables,
                                  vf::glm_mmap_embed::StreamLookup stream_lookup,
                                  bool active) noexcept {
    auto& m = *static_cast<vf::Model*>(handle);
    vf::glm_mmap_embed::Source src;
    src.stream_tables = stream_tables;
    src.stream_lookup = stream_lookup;
    src.prefix = prefix ? prefix : "";
    src.vocab_size = vocab_size;
    src.hidden_size = hidden_size;
    src.bits = bits;
    src.group_size = group_size;
    src.f16_data = f16_data;
    src.gguf_encoding = gguf_encoding;
    src.raw_row_bytes = raw_row_bytes;
    src.raw_decode = gguf_encoding == UINT32_MAX ? nullptr : &vf::gguf::decode_embedding_rows;
    const auto install = [&](auto& weights) {
        weights.streamed_embed_standby = src;
        if (active) weights.streamed_embed = std::move(src);
    };
    if (m.deepseek) {
        src.prefix = m.deepseek->key("embed");
        install(m.deepseek->weights);
    } else if (m.inkling2) {
        install(*m.inkling2);
    } else if (m.ernie55) {
        install(*m.ernie55);
    } else if (m.nemochonk) {
        return m.nemochonk->install_embedding(std::move(src), active);
    } else if (m.bailing) {
        return m.bailing->install_embedding(std::move(src), active);
    } else {
        install(m.weights);
    }
    return true;
}

void vf_text_set_ple_stream_layer(void* model, size_t layer_idx, const void* tables,
                                  size_t shard_rows, int head_width, int group_size, int bits,
                                  uint32_t gguf_encoding, bool f16_scales,
                                  vf::ple_detail::PackRows pack,
                                  vf::ple_detail::PrefetchRows prefetch,
                                  bool active) noexcept {
    auto& m = *static_cast<vf::Model*>(model);
    const auto encoding = gguf_encoding == UINT32_MAX
        ? std::nullopt : std::optional{static_cast<vf::gguf::Encoding>(gguf_encoding)};
    const vf::ple_detail::MappedSource src{
        tables, shard_rows, pack, head_width, group_size, bits, prefetch, encoding, f16_scales};
    if (m.ple_standby_by_layer.size() <= layer_idx) {
        m.ple_standby_by_layer.resize(layer_idx + 1);
    }
    m.ple_standby_by_layer[layer_idx] = src;
    if (active) {
        if (m.ple_by_layer.size() <= layer_idx) {
            m.ple_by_layer.resize(layer_idx + 1);
        }
        m.ple_by_layer[layer_idx] = src;
    }
}

uint64_t vf_text_resident_table_bytes(const void* handle) noexcept {
    if (!handle) {
        return 0;
    }
    const auto& model = *static_cast<const vf::Model*>(handle);
    if (model.inkling2) {
        const auto& m = *model.inkling2;
        return m.streamed_embed_standby && m.embed.ndim() == 2 ? m.embed.nbytes() : 0;
    }
    if (model.bailing) {
        const auto& m = *model.bailing;
        return m.streamed_embed_standby && m.word_embeddings.ndim() == 2 ? m.word_embeddings.nbytes() : 0;
    }
    if (model.ernie55) {
        const auto& m = *model.ernie55;
        return m.streamed_embed_standby && m.embed_tokens.ndim() == 2 ? m.embed_tokens.nbytes() : 0;
    }
    if (model.nemochonk) {
        return model.nemochonk->resident_embed_bytes();
    }
    const auto& weights = model.deepseek ? model.deepseek->weights : model.weights;
    const auto& tensors = weights.tensors;
    uint64_t total = 0;
    auto add_if_present = [&](const std::string& name) {
        if (auto it = tensors.find(name); it != tensors.end()) {
            total += static_cast<uint64_t>(it->second.nbytes());
        }
    };
    if (model.glm && (model.glm_embedding_standby || model.weights.streamed_embed_standby)) {
        const auto base = std::string(vf::glm53::trunk) + "embed_tokens";
        for (const char* comp : {".weight", ".scales", ".biases"}) {
            add_if_present(base + comp);
        }
        return total;
    }
    for (size_t i = 0; i < model.layers.size(); ++i) {
        const auto& layer = model.layers[i];
        // Only a layer with a stream to switch to can give up its resident table.
        const bool streams = i < model.ple_standby_by_layer.size() && model.ple_standby_by_layer[i];
        if (!layer.has_ple || !streams) {
            continue;
        }
        const auto shard_prefix = layer.prefix + ".ple.ple_embedding.ngram_embedding.shards.";
        for (int shard = 0; shard < vf::ple_detail::shards; ++shard) {
            const auto key = shard_prefix + std::to_string(shard);
            for (const char* comp : {".weight", ".scales", ".biases"}) {
                add_if_present(key + comp);
            }
        }
    }
    if (weights.streamed_embed_standby && !weights.streamed_embed_standby.prefix.empty()) {
        const auto& base = weights.streamed_embed_standby.prefix;
        for (const char* comp : {".weight", ".scales", ".biases"}) {
            add_if_present(base + comp);
        }
    }
    return total;
}

int vf_text_evict_resident_tables(void* handle, uint64_t* evicted_bytes,
                                  char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!handle) {
            throw std::invalid_argument("null model handle for table eviction");
        }
        auto& model = *static_cast<vf::Model*>(handle);
        vf::sync_current_thread_streams();
        if (model.glm && model.glm_embedding_standby) {
            model.glm_embedding = model.glm_embedding_standby;
        }
        auto& weights = model.deepseek ? model.deepseek->weights : model.weights;
        if (weights.streamed_embed_standby) {
            weights.streamed_embed = weights.streamed_embed_standby;
        }
        if (!model.ple_standby_by_layer.empty()) {
            if (model.ple_by_layer.size() < model.ple_standby_by_layer.size()) {
                model.ple_by_layer.resize(model.ple_standby_by_layer.size());
            }
            for (size_t i = 0; i < model.ple_standby_by_layer.size(); ++i) {
                if (model.ple_standby_by_layer[i]) {
                    model.ple_by_layer[i] = model.ple_standby_by_layer[i];
                }
            }
        }
        ++model.weights.resident_ple_epoch;

        auto& tensors = weights.tensors;
        uint64_t freed = model.ernie55 ? model.ernie55->evict_embedding() : 0;
        if (model.nemochonk) freed += model.nemochonk->evict_embedding();
        if (model.bailing) freed += model.bailing->evict_embedding();
        if (model.inkling2 && model.inkling2->streamed_embed_standby && model.inkling2->embed.ndim() == 2) {
            auto& m = *model.inkling2;
            m.streamed_embed = m.streamed_embed_standby;
            freed += m.embed.nbytes();
            m.embed = vf::Array(0.0f);
        }
        auto erase_if_present = [&](const std::string& name) {
            if (auto it = tensors.find(name); it != tensors.end()) {
                freed += static_cast<uint64_t>(it->second.nbytes());
                tensors.erase(it);
            }
        };
        if (model.glm && model.glm_embedding) {
            const auto base = std::string(vf::glm53::trunk) + "embed_tokens";
            for (const char* comp : {".weight", ".scales", ".biases"}) {
                erase_if_present(base + comp);
            }
        }
        for (size_t i = 0; i < model.layers.size(); ++i) {
            if (!model.layers[i].has_ple || !model.ple_source(i)) {
                continue;
            }
            const auto shard_prefix =
                model.layers[i].prefix + ".ple.ple_embedding.ngram_embedding.shards.";
            for (int shard = 0; shard < vf::ple_detail::shards; ++shard) {
                const auto key = shard_prefix + std::to_string(shard);
                for (const char* comp : {".weight", ".scales", ".biases"}) {
                    erase_if_present(key + comp);
                }
            }
        }
        if (weights.streamed_embed && !weights.streamed_embed.prefix.empty()) {
            const auto& base = weights.streamed_embed.prefix;
            for (const char* comp : {".weight", ".scales", ".biases"}) {
                erase_if_present(base + comp);
            }
            weights.iq4_nl.erase(base);
            weights.overrides.erase(base);
            weights.modes.erase(base);
        }
        if (evicted_bytes) {
            *evicted_bytes = freed;
        }
        vf::mx::clear_cache();
    });
}

extern "C" int vf_ernie55_model_new(const vf::ernie55::NativeConfig* config, bool with_dspark, void** output,
                                    char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!config || !output) throw std::invalid_argument("invalid ERNIE 5.5 configuration");
        vf::set_default_device(vf::mx::Device::gpu);
        auto model = std::make_unique<vf::Model>(false, false);
        model->max_context = config->max_position_embeddings;
        model->ernie55.emplace(config->config(), with_dspark);
        *output = model.release();
    });
}

static vf::Model& ernie55_loading_model(void* handle) {
    if (!handle) throw std::invalid_argument("missing ERNIE 5.5 model");
    auto& model = *static_cast<vf::Model*>(handle);
    if (!model.ernie55 || model.ernie55_finished) {
        throw std::invalid_argument("ERNIE 5.5 model cannot accept more weights");
    }
    return model;
}

extern "C" int vf_ernie55_load_packed_lm_head(void* handle, int fd, uint64_t byte_offset,
                                            bool* packed, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!packed) throw std::invalid_argument("missing ERNIE 5.5 packed head result");
        *packed = ernie55_loading_model(handle).ernie55->try_load_packed_lm_head(fd, byte_offset);
    });
}

extern "C" int vf_ernie55_load_tensor(void* handle, const char* name,
                                      const vf::bailing::TensorView* tensor,
                                      char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!name || !tensor) throw std::invalid_argument("invalid ERNIE 5.5 tensor");
        ernie55_loading_model(handle).ernie55->load_tensor(name, tensor->copy());
    });
}

extern "C" int vf_ernie55_load_expert_bank(void* handle, int32_t layer, int32_t projection,
                                           bool draft, uint32_t** packed, uint8_t** scales,
                                           char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& model = *ernie55_loading_model(handle).ernie55;
        const bool valid_layer = draft
            ? (model.dspark && layer >= 0 && layer < static_cast<int>(model.dspark->stages.size()))
            : model.config.is_moe_layer(layer);
        if (!packed || !scales || !valid_layer || projection < 0 || projection > 2) {
            throw std::invalid_argument("invalid ERNIE 5.5 expert bank");
        }
        const auto& cfg = model.config;
        const int rows = projection == 1 ? cfg.moe_latent_size : cfg.moe_intermediate_size;
        const int cols = projection == 1 ? cfg.moe_intermediate_size : cfg.moe_latent_size;
        const size_t elements = static_cast<size_t>(cfg.n_routed_experts) * rows * cols;
        constexpr int pack = vf::ernie55::kMxfp4ValsPerU32;
        constexpr int group = vf::ernie55::kMxfp4GroupSize;
        vf::mx::array weight(vf::mx::allocator::malloc(elements / pack * sizeof(uint32_t)),
                             {cfg.n_routed_experts, rows, cols / pack}, vf::mx::uint32);
        vf::mx::array scale(vf::mx::allocator::malloc(elements / group),
                            {cfg.n_routed_experts, rows, cols / group}, vf::mx::uint8);
        model.load_expert_bank(layer, projection, weight, scale, draft);
        *packed = weight.data<uint32_t>();
        *scales = scale.data<uint8_t>();
    });
}

extern "C" int vf_ernie55_finish(void* handle, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& model = ernie55_loading_model(handle);
        model.ernie55->finish_weights();
        model.ernie55_identity = vf::ernie55::compute_identity(*model.ernie55);
        model.ernie55_finished = true;
    });
}

static vf::Model& nemochonk_loading_model(void* handle) {
    if (!handle) throw std::invalid_argument("missing NemoChonk model");
    auto& model = *static_cast<vf::Model*>(handle);
    if (!model.nemochonk || model.nemochonk_finished) {
        throw std::invalid_argument("NemoChonk model cannot accept more weights");
    }
    return model;
}

extern "C" int vf_nemochonk_model_new(const vf::nemochonk::NativeConfig* config, void** output,
                                      char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!config || !output) throw std::invalid_argument("invalid NemoChonk configuration");
        vf::set_default_device(vf::mx::Device::gpu);
        auto model = std::make_unique<vf::Model>(false, false);
        model->max_context = static_cast<size_t>(config->max_position_embeddings);
        model->nemochonk.emplace(*config);
        *output = model.release();
    });
}

extern "C" int vf_nemochonk_load_packed_lm_head(void* handle, int fd, uint64_t byte_offset,
                                                bool* packed, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!packed) throw std::invalid_argument("missing NemoChonk packed head result");
        *packed = nemochonk_loading_model(handle).nemochonk->try_load_packed_lm_head(fd, byte_offset);
    });
}

extern "C" int vf_nemochonk_load_tensor(void* handle, const char* name,
                                        const vf::nemochonk::TensorView* tensor,
                                        char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!name || !tensor) throw std::invalid_argument("invalid NemoChonk tensor");
        nemochonk_loading_model(handle).nemochonk->load_tensor(name, *tensor);
    });
}

extern "C" int vf_nemochonk_load_mxfp8_linear(void* handle, const char* weight_name,
                                              const vf::nemochonk::TensorView* packed_u32,
                                              const vf::nemochonk::TensorView* scales_u8,
                                              char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!weight_name || !packed_u32 || !scales_u8) {
            throw std::invalid_argument("invalid NemoChonk MXFP8 linear arguments");
        }
        nemochonk_loading_model(handle).nemochonk->load_mxfp8_linear(weight_name, *packed_u32, *scales_u8);
    });
}

extern "C" int vf_nemochonk_load_affine_linear(void* handle, const char* weight_name,
                                               const vf::nemochonk::TensorView* packed_u32,
                                               const vf::nemochonk::TensorView* scales_bf16,
                                               const vf::nemochonk::TensorView* biases_bf16,
                                               int bits, int group_size,
                                               char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!weight_name || !packed_u32 || !scales_bf16 || !biases_bf16) {
            throw std::invalid_argument("invalid NemoChonk affine linear arguments");
        }
        nemochonk_loading_model(handle).nemochonk->load_affine_linear(
            weight_name, *packed_u32, *scales_bf16, *biases_bf16, bits, group_size);
    });
}

extern "C" int vf_nemochonk_alloc_mxfp4_expert_bank(void* handle, int sublayer, int matrix_idx,
                                                    uint32_t** out_words, uint8_t** out_scales,
                                                    size_t* word_count, size_t* scale_bytes,
                                                    char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!out_words || !out_scales || !word_count || !scale_bytes) {
            throw std::invalid_argument("invalid NemoChonk MXFP4 expert bank arguments");
        }
        *out_words = nemochonk_loading_model(handle).nemochonk->allocate_mxfp4_expert_bank(
            sublayer, matrix_idx, out_scales, word_count, scale_bytes);
    });
}

extern "C" int vf_nemochonk_finish(void* handle, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& model = nemochonk_loading_model(handle);
        model.nemochonk->finish();
        model.nemochonk_identity = vf::nemochonk::compute_identity(*model.nemochonk);
        model.nemochonk_finished = true;
    });
}

extern "C" int vf_inkling2_model_new(const vf::inkling2::NativeConfig* config,
                                     void** output, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!config || !output) throw std::invalid_argument("invalid Inkling 2 configuration");
        vf::set_default_device(vf::mx::Device::gpu);
        auto model = std::make_unique<vf::Model>(false, false);
        model->max_context = config->max_position_embeddings;
        auto cfg = config->config();
        model->inkling2.emplace(cfg);
        if (vf::overlap_decode_prewarm_enabled()) {
            model->load_prewarm.start([cfg = std::move(cfg)]() {
                const vf::inkling2::Inkling2Model scratch(cfg);
                vf::inkling2::prewarm_decode(scratch);
            });
        }
        *output = model.release();
    });
}

static vf::Model& inkling2_loading_model(void* handle) {
    if (!handle) throw std::invalid_argument("missing Inkling 2 model");
    auto& model = *static_cast<vf::Model*>(handle);
    if (!model.inkling2 || model.inkling2_finished) {
        throw std::invalid_argument("Inkling 2 model cannot accept more weights");
    }
    return model;
}

extern "C" int vf_inkling2_text_load_tensor(void* handle, const char* name,
                                           const vf::inkling2::TensorView* tensor,
                                           char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!name || !tensor) throw std::invalid_argument("invalid Inkling 2 tensor");
        vf::inkling2::load_tensor(*inkling2_loading_model(handle).inkling2, name, *tensor);
    });
}

extern "C" int vf_inkling2_text_load_expert_nvfp4(void* handle, int32_t layer, int32_t projection,
                                                 const vf::inkling2::TensorView* weight,
                                                 const vf::inkling2::TensorView* scales,
                                                 const vf::inkling2::TensorView* amax, float denominator,
                                                 char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!weight || !scales || !amax || !std::isfinite(denominator) || denominator <= 0) {
            throw std::invalid_argument("invalid Inkling 2 NVFP4 expert bank");
        }
        vf::inkling2::load_expert_nvfp4(*inkling2_loading_model(handle).inkling2,
                                       layer, projection, *weight, *scales, *amax, denominator);
    });
}

extern "C" int vf_inkling2_text_load_expert_mxfp8(void* handle, int32_t layer, int32_t projection,
                                                 const vf::inkling2::TensorView* weight,
                                                 const vf::inkling2::TensorView* scales,
                                                 char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!weight || !scales) throw std::invalid_argument("invalid Inkling 2 MXFP8 expert bank");
        vf::inkling2::load_expert_mxfp8(*inkling2_loading_model(handle).inkling2,
                                       layer, projection, *weight, *scales);
    });
}

extern "C" int vf_inkling2_text_load_mtp_tensor(void* handle, const char* name,
                                               const vf::inkling2::TensorView* tensor,
                                               char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!name || !tensor) throw std::invalid_argument("invalid Inkling 2 MTP tensor");
        vf::inkling2::load_mtp_tensor(*inkling2_loading_model(handle).inkling2, name, *tensor);
    });
}

extern "C" int vf_inkling2_load_unembed_from_fd(void* handle, int fd, uint64_t byte_offset,
                                              char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& model = inkling2_loading_model(handle);
        model.load_prewarm.join();
        vf::inkling2::load_unembed_from_fd(*model.inkling2, fd, byte_offset);
    });
}

extern "C" int vf_inkling2_finish(void* handle, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& model = inkling2_loading_model(handle);
        model.load_prewarm.join();
        model.inkling2->prepare_derived_weights();
        model.inkling2->validate();
        model.inkling2_identity = vf::inkling2::compute_identity(*model.inkling2);
        if (!model.load_prewarm.completed.load(std::memory_order_acquire) &&
            !vf::skip_decode_prewarm()) {
            vf::inkling2::prewarm_decode(*model.inkling2);
        }
        model.inkling2_finished = true;
    });
}

int vf_bailing_model_new(const vf::bailing::NativeConfig* config, uint32_t kv_mode,
                         void** output, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!config || !output || kv_mode > 1 || config->shared_inter_size <= 0 ||
            (config->routed_count && !config->routed_limits) ||
            (config->shared_count && !config->shared_limits)) {
            throw std::invalid_argument("invalid Bailing model configuration");
        }
        vf::set_default_device(vf::mx::Device::gpu);
        auto model = std::make_unique<vf::Model>(false, false);
        model->max_context = config->max_position_embeddings;
        model->bailing_kv_mode = static_cast<vf::bailing::LatentKvMode>(kv_mode);
        model->bailing_shared_size = config->shared_inter_size;
        model->bailing.emplace(config->config());
        vf::bailing::initialize_weights(*model->bailing);
        if (vf::overlap_decode_prewarm_enabled()) {
            model->load_prewarm.start([cfg = model->bailing->config]() {
                vf::bailing::prewarm_decode_geometry(cfg);
            });
        }
        *output = model.release();
    });
}

extern "C" int vf_bailing_load_packed_lm_head(void* handle, int fd, uint64_t byte_offset,
                                            bool* loaded, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!handle || !loaded) throw std::invalid_argument("invalid Bailing packed head arguments");
        auto& model = *static_cast<vf::Model*>(handle);
        if (!model.bailing || model.bailing_finished) {
            throw std::invalid_argument("Bailing model cannot accept more weights");
        }
        *loaded = vf::bailing::try_load_packed_lm_head(*model.bailing, fd, byte_offset);
    });
}

int vf_bailing_load_tensor(void* handle, int32_t layer, const char* name,
                           const vf::bailing::TensorView* tensor, const vf::bailing::TensorView* scales,
                           char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!handle || !name || !tensor) throw std::invalid_argument("invalid Bailing tensor arguments");
        auto& model = *static_cast<vf::Model*>(handle);
        if (model.bailing_finished) throw std::invalid_argument("Bailing model is already loaded");
        vf::bailing::load_tensor(model.bailing.value(), layer, model.bailing_shared_size, name, *tensor, scales);
    });
}

int vf_bailing_load_expert_bank(void* handle, int32_t layer, int32_t projection, int32_t bits,
                                const vf::bailing::TensorView* weight, const vf::bailing::TensorView* scales,
                                const vf::bailing::TensorView* biases, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!handle || !weight || !scales) throw std::invalid_argument("invalid Bailing expert bank arguments");
        auto& model = *static_cast<vf::Model*>(handle);
        if (model.bailing_finished) throw std::invalid_argument("Bailing model is already loaded");
        vf::bailing::load_expert_bank(model.bailing.value(), layer, projection, bits, *weight, *scales, biases);
    });
}

int vf_bailing_finish(void* handle, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!handle) throw std::invalid_argument("invalid Bailing model");
        auto& model = *static_cast<vf::Model*>(handle);
        if (!model.bailing) throw std::invalid_argument("invalid Bailing model");
        if (model.bailing_finished) return;
        model.load_prewarm.join();
        vf::bailing::finish_weights(model.bailing.value(), model.bailing_shared_size);
        model.bailing_identity = vf::bailing::compute_identity(model.bailing.value(), model.bailing_kv_mode);
        vf::bailing::prewarm_decode(*model.bailing,
            model.load_prewarm.completed.load(std::memory_order_acquire));
        model.bailing_finished = true;
    });
}

uint32_t vf_dsv41_prefill_chunk_rows(size_t max_streams) noexcept {
    return static_cast<uint32_t>(vf::dsv41::prefill_chunk_rows_for_streams(max_streams));
}

int vf_dsv41_model_new(int max_context, const int32_t* ratios, size_t count,
                       bool cone, int32_t image_token, int32_t bos_token, int32_t prefill_chunk_rows,
                       void** output, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        vf::set_default_device(vf::mx::Device::gpu);
        if (max_context <= 0 || (count != 4 && count != 40) || prefill_chunk_rows <= 0) {
            throw std::invalid_argument("invalid DeepSeek model geometry");
        }
        auto cfg = vf::dsv41::Config::checkpoint(static_cast<int>(count));
        cfg.max_position_embeddings = max_context;
        cfg.bos_token_id = bos_token;
        cfg.compress_ratios.assign(ratios, ratios + count);
        cfg.prefill_chunk_rows = prefill_chunk_rows;
        auto model = std::make_unique<vf::Model>(false, false);
        model->max_context = max_context;
        model->deepseek.emplace(std::move(cfg), vf::Weights{}, "");
        model->deepseek_cone = cone;
        model->deepseek_image_token = image_token;
        *output = model.release();
    });
}

extern "C" int vf_dsv41_set_dspark(void* handle,
                                   int32_t num_stages,
                                   int32_t block_size,
                                   int32_t noise_token_id,
                                   const int32_t* target_layer_ids,
                                   size_t target_layer_count,
                                   int32_t markov_rank,
                                   int32_t n_routed_experts,
                                   int32_t num_experts_per_tok,
                                   char* error,
                                   size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!handle || num_stages <= 0 || !target_layer_ids || target_layer_count == 0) {
            throw std::invalid_argument("invalid DeepSeek DSpark configuration");
        }
        auto& ds = *static_cast<vf::Model*>(handle)->deepseek;
        ds.config.dspark_num_stages = num_stages;
        ds.config.dspark_block_size = block_size;
        ds.config.dspark_noise_token_id = noise_token_id;
        ds.config.dspark_target_layer_ids.assign(target_layer_ids, target_layer_ids + target_layer_count);
        ds.config.dspark_markov_rank = markov_rank;
        ds.config.dspark_n_routed_experts = n_routed_experts;
        ds.config.dspark_num_experts_per_tok = num_experts_per_tok;
        ds.config.dspark_ring_size = std::max(ds.config.dspark_ring_size,
                                              ds.config.window_size + vf::dsv41::kDefaultRingSlack);
        ds.config.validate();
    });
}

static void materialize_tensors(std::vector<vf::Array>& loaded) {
    constexpr size_t batch_size = 64;
    for (size_t start = 0; start < loaded.size(); start += batch_size) {
        const size_t end = std::min(start + batch_size, loaded.size());
        std::vector<vf::Array> chunk;
        chunk.reserve(end - start);
        for (size_t i = start; i < end; ++i) {
            if (!loaded[i].is_available() || loaded[i].has_primitive()) {
                chunk.push_back(loaded[i]);
            }
        }
        if (!chunk.empty()) {
            vf::mx::eval(chunk);
        }
    }
}

int vf_dsv41_load_shard(void* handle, int fd, const char* path, const char* const* names,
                        const char* const* keys, size_t count, char* error,
                        size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& weights = static_cast<vf::Model*>(handle)->deepseek->weights;
        auto [source, metadata] = fd >= 0
            ? vf::mx::load_safetensors(
                  std::make_shared<vf::PinnedFdReader>(fd, path ? std::string(path) : std::string()),
                  vf::mx::Device::cpu)
            : [&] {
                  if (!path || path[0] == '\0') {
                      throw std::invalid_argument("DeepSeek shard path is empty");
                  }
                  return vf::load_safetensors_nocache(std::filesystem::path(path), "DeepSeek shard");
              }();
        std::vector<vf::Array> loaded;
        loaded.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            auto node = source.extract(names[i]);
            if (node.empty()) {
                throw std::runtime_error(std::string("missing DeepSeek tensor ") + names[i]);
            }
            vf::insert_tensor(weights, keys[i], std::move(node.mapped()));
            loaded.push_back(weights.tensors.at(keys[i]));
        }
        materialize_tensors(loaded);
    });
}

static std::optional<vf::dsv41::Woa8Policy> adopt_dsv41_woa8_prefix(
    vf::dsv41::Model& model, const std::string& prefix,
    const uint8_t* codes, const uint8_t* exponents) {
    const auto& cfg = model.config;
    const auto& source = model.weights.get(prefix + ".weight");
    const int rows = cfg.o_groups * cfg.o_lora_rank;
    const int cols = cfg.num_heads / cfg.o_groups * cfg.head_dim;
    if (source.shape() != vf::mx::Shape{rows, cols}) {
        throw std::invalid_argument("invalid DeepSeek attention output shape");
    }
    auto packed = vf::mx::contiguous(
        vf::mx::view(vf::Array(codes, {rows, cols}, vf::mx::uint8), vf::mx::uint32));
    auto scales = vf::mx::contiguous(vf::Array(exponents, {rows, cols / 32}, vf::mx::uint8));
    const auto make_probe = [&](int width) {
        auto pattern = vf::mx::arange(cfg.o_groups * width * cols);
        auto phases = vf::mx::multiply(vf::mx::astype(pattern, vf::mx::float32), vf::Array(0.113f));
        auto probe = vf::mx::astype(
            vf::mx::reshape(vf::mx::sin(phases), {width, cfg.o_groups, cols}),
            vf::mx::bfloat16);
        return vf::dsv41::quant::act_quant_bf16_gpu(probe, cfg.swa_main_group_size);
    };
    const auto policy = vf::dsv41::woa8_probe_policy(
        packed, scales, source, cfg.o_groups, cfg.o_lora_rank, cols, make_probe);
    if (!policy) {
        return std::nullopt;
    }
    vf::mx::eval(packed, scales);
    model.weights.tensors.insert_or_assign(prefix + ".weight", std::move(packed));
    model.weights.tensors.insert_or_assign(prefix + ".scales", std::move(scales));
    model.weights.overrides.insert_or_assign(prefix, vf::Quant{32, 8});
    model.weights.modes.insert_or_assign(prefix, vf::quant_mode(3));
    return policy;
}

int vf_dsv41_try_woa8(void* handle, int layer, const uint8_t* codes,
                      const uint8_t* exponents, bool* adopted, char* error,
                      size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        *adopted = false;
        if (!vf::dsv41::woa8_enabled()) {
            return;
        }
        auto& model = *static_cast<vf::Model*>(handle)->deepseek;
        if (const auto policy = adopt_dsv41_woa8_prefix(
                model, model.layer_key(layer) + ".attn.wo_a", codes, exponents)) {
            model.set_woa8_policy(layer, *policy);
            *adopted = true;
        }
        vf::mx::clear_cache();
    });
}

int vf_dsv41_try_dspark_woa8(void* handle, int stage, const uint8_t* codes,
                             const uint8_t* exponents, bool* adopted, char* error,
                             size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        *adopted = false;
        if (!vf::dsv41::woa8_enabled()) {
            return;
        }
        auto& model = *static_cast<vf::Model*>(handle)->deepseek;
        if (const auto policy = adopt_dsv41_woa8_prefix(
                model, model.dspark_stage_key(stage) + ".attn.wo_a", codes, exponents)) {
            model.set_dspark_woa8_policy(stage, *policy);
            *adopted = true;
        }
        vf::mx::clear_cache();
    });
}

void vf_dsv41_finish(void* handle, const void* reader, vf::DeepSeekEngramRead read,
                     vf::DeepSeekEngramPrefetch prefetch_decode,
                     uint64_t weight_digest, uint64_t config_digest,
                     uint32_t engram_bits, uint32_t engram_group_size) noexcept {
    auto& model = *static_cast<vf::Model*>(handle);
    model.deepseek_reader = reader;
    model.deepseek_read = read;
    model.deepseek_prefetch = prefetch_decode;
    model.deepseek_engram_bits = engram_bits;
    model.deepseek_engram_group_size = engram_group_size;
    model.deepseek_identity.weight_digest = weight_digest;
    model.deepseek_identity.config_digest = config_digest;
    if (model.deepseek) {
        try {
            model.deepseek->refresh_bos_sink_guard();
        } catch (...) {
            model.deepseek->has_bos_sink_guard = false;
            model.deepseek->bos_sink_bias.clear();
        }
    }
    if (!model.deepseek || prefetch_decode == nullptr || vf::mx::default_device() != vf::mx::Device::gpu) {
        return;
    }
    try {
        auto& dsv = *model.deepseek;
        const auto& cfg = dsv.config;
        std::vector<vf::Array> warm;
        if (cfg.vocab_size >= 2) {
            auto scores = vf::mx::zeros({1, cfg.vocab_size}, vf::mx::float32);
            auto health = vf::health_arrays(scores);
            warm.push_back(std::move(health.top1));
            warm.push_back(std::move(health.margin));
            warm.push_back(std::move(health.lse));
            warm.push_back(std::move(health.finite));
            warm.push_back(std::move(health.argmax));
        }
        if (!cfg.engram_layers.empty()) {
            if (engram_bits == 0) {
                warm.push_back(vf::dsv41::detail::dequantize_engram_fp8_gpu(
                    vf::mx::zeros({1, 6144}, vf::mx::uint8),
                    vf::mx::zeros({1, 192}, vf::mx::uint8)));
            }
            if (cfg.hidden_size > 64 && cfg.hidden_size % 4 == 0 && cfg.hc_mult >= 2) {
                auto h = vf::mx::zeros({1, cfg.hc_mult, cfg.hidden_size}, vf::mx::bfloat16);
                auto kv = vf::mx::zeros({1, (cfg.hc_mult + 1) * cfg.hidden_size}, vf::mx::bfloat16);
                auto qw = vf::mx::zeros({cfg.hc_mult, cfg.hidden_size}, vf::mx::bfloat16);
                auto kw = vf::mx::zeros({cfg.hc_mult, cfg.hidden_size}, vf::mx::bfloat16);
                auto mask = vf::Array({true}, {1}, vf::mx::bool_);
                vf::mx::eval({h, kv, qw, kw, mask});
                warm.push_back(vf::dsv41::detail::engram_merge(
                    h, kv, qw, kw, std::nullopt, cfg.hc_mult, cfg.hidden_size, cfg.norm_eps));
                warm.push_back(vf::dsv41::detail::engram_merge(
                    h, kv, qw, kw, mask, cfg.hc_mult, cfg.hidden_size, cfg.norm_eps));
            }
            const std::string wkv_key = dsv.layer_key(cfg.engram_layers.front()) + ".engram.wkv";
            if (dsv.weights.has(wkv_key + ".weight") && dsv.weights.has(wkv_key + ".scales") &&
                dsv.weights.mode(wkv_key) == vf::QuantMode::mxfp8 && !dsv.weights.biases(wkv_key).has_value()) {
                const auto q = dsv.weights.quant(wkv_key);
                const auto& w = dsv.weights.get(wkv_key + ".weight");
                const auto& s = dsv.weights.get(wkv_key + ".scales");
                if (q.group_size == 32 && q.bits == 8 && w.ndim() == 2 && s.ndim() == 2) {
                    const int cols = w.shape(1) * 4;
                    for (int rows : {1, 64, 256}) {
                        auto x = vf::mx::zeros({rows, cols}, vf::mx::bfloat16);
                        warm.push_back(vf::mx::quantized_matmul(
                            x, w, s, std::nullopt, true, 32, 8, "mxfp8"));
                    }
                }
            }
        }
        if (!warm.empty()) {
            vf::mx::eval(warm);
            warm.clear();
            vf::mx::synchronize();
        }
    } catch (...) {
        // Warmup is best effort inside noexcept FFI finalization.
    }
    vf::mx::clear_cache();
}

// Calibrated 2/3-bit quantization of DeepSeek-V4.1 (`vesperforge quantize --recipe oqe`).
// Rust loads one layer's tensors at a time into a model from vf_dsv41_model_new and drives
// the passes of deepseek41_calib.hpp over window files on disk.

// Drop the tensors whose names start with `prefix`, wait for the GPU and release the cache.
int vf_dsv41_calib_unload(void* handle, const char* prefix, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& weights = static_cast<vf::Model*>(handle)->deepseek->weights;
        const std::string head(prefix);
        std::erase_if(weights.tensors, [&](const auto& entry) { return entry.first.starts_with(head); });
        vf::mx::synchronize();
        vf::mx::clear_cache();
    });
}

// Embed a window and write its state before layer 0. Needs the embedding.
int vf_dsv41_calib_begin(void* handle, const int32_t* tokens, size_t count, int chunk_rows, const char* path,
                         char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        const auto& model = vf::calib_model(handle);
        for (size_t i = 0; i < count; ++i) {
            if (tokens[i] < 0 || tokens[i] >= model.config.vocab_size) {
                throw std::invalid_argument("calibration token out of range");
            }
        }
        vf::dsv41::calib::write_window(vf::dsv41::calib::begin_window(model, {tokens, count}, chunk_rows), path);
    });
}

int vf_dsv41_calib_gram_new(void* handle, int first, int count, void** output, char* error,
                            size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        *output = new vf::dsv41::calib::GramGroup(
            vf::dsv41::calib::gram_group(vf::calib_model(handle).config, first, count));
    });
}

void vf_dsv41_calib_gram_free(void* group) noexcept {
    delete static_cast<vf::dsv41::calib::GramGroup*>(group);
}

// Pass A of `layer` over the window file `path` for the experts of `group`.
int vf_dsv41_calib_gram_add(void* handle, int layer, const char* path, void* group, char* error,
                            size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        const auto& model = vf::calib_model(handle);
        auto state = vf::dsv41::calib::read_window(path);
        const vf::CalibEngram engram(*static_cast<vf::Model*>(handle), state);
        vf::dsv41::calib::gram_pass(model, layer, state, engram.callback(), vf::precision::exact,
                                    *static_cast<vf::dsv41::calib::GramGroup*>(group));
    });
}

void* vf_dsv41_calib_quant_new() noexcept {
    return new (std::nothrow) vf::dsv41::calib::LayerQuant();
}

void vf_dsv41_calib_quant_free(void* quant) noexcept {
    delete static_cast<vf::dsv41::calib::LayerQuant*>(quant);
}

// Rotate the routed experts of `layer` in `quant` (`--recipe oqh`): gate and up share
// `gu_words` (`hidden / 32` words) in blocks of `gu_block`, down takes `down_words`.
int vf_dsv41_calib_quant_set_oqh(void* handle, int layer, void* quant, int gu_block, const uint32_t* gu_words,
                                 size_t gu_count, int down_block, const uint32_t* down_words, size_t down_count,
                                 char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        vf::dsv41::calib::set_layer_oqh(vf::calib_model(handle), layer,
                                        *static_cast<vf::dsv41::calib::LayerQuant*>(quant), gu_block,
                                        {gu_words, gu_count}, down_block, {down_words, down_count});
    });
}

int vf_dsv41_calib_solve(void* handle, int layer, void* group, void* quant, int batch, char* error,
                         size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        vf::dsv41::calib::solve_group(vf::calib_model(handle), layer,
                                      *static_cast<const vf::dsv41::calib::GramGroup*>(group),
                                      *static_cast<vf::dsv41::calib::LayerQuant*>(quant), batch);
    });
}

// Join the groups and report the tensor count and the solver paths (six counts).
int vf_dsv41_calib_quant_finish(void* quant, size_t* count, int64_t* paths, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& q = *static_cast<vf::dsv41::calib::LayerQuant*>(quant);
        vf::dsv41::calib::finish(q);
        *count = q.tensors.size();
        std::copy(q.paths.begin(), q.paths.end(), paths);
    });
}

// Tensor `index` of a finished layer, in name order. `dtype` is 0 for U32 and 1 for BF16.
// The bytes stay valid until the layer is freed.
int vf_dsv41_calib_quant_tensor(void* quant, size_t index, char* name, size_t name_capacity, int32_t* dtype,
                                int32_t* shape, const uint8_t** data, size_t* bytes, char* error,
                                size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        const auto& q = *static_cast<const vf::dsv41::calib::LayerQuant*>(quant);
        if (index >= q.tensors.size()) {
            throw std::out_of_range("layer tensor index out of range");
        }
        auto it = std::next(q.tensors.begin(), std::ptrdiff_t(index));
        const auto& [key, tensor] = *it;
        if (key.size() + 1 > name_capacity || tensor.ndim() != 3) {
            throw std::invalid_argument("layer tensor does not fit");
        }
        std::memcpy(name, key.c_str(), key.size() + 1);
        *dtype = tensor.dtype() == vf::mx::uint32 ? 0 : tensor.dtype() == vf::mx::bfloat16 ? 1 : -1;
        if (*dtype < 0) {
            throw std::invalid_argument("layer tensor has an unexpected dtype");
        }
        for (int i = 0; i < 3; ++i) {
            shape[i] = tensor.shape(i);
        }
        *data = tensor.data<uint8_t>();
        *bytes = tensor.nbytes();
    });
}

// Pass B: run `layer` over the window file `input` and write it to `output`. With `sums`
// (gu2, gu3, values), compare the candidates of `quant`. With `top`, also write the teacher
// top 128 records of the window after the last layer.
int vf_dsv41_calib_advance(void* handle, int layer, const char* input, const char* output, const void* quant,
                           double* sums, const char* top, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        const auto& model = vf::calib_model(handle);
        auto state = vf::dsv41::calib::read_window(input);
        {
            const vf::CalibEngram engram(*static_cast<vf::Model*>(handle), state);
            vf::dsv41::calib::DeltaSums delta;
            vf::dsv41::calib::advance(model, layer, state, engram.callback(), vf::precision::exact,
                                      static_cast<const vf::dsv41::calib::LayerQuant*>(quant),
                                      sums ? &delta : nullptr);
            if (sums) {
                sums[0] += delta.gu2;
                sums[1] += delta.gu3;
                sums[2] += double(delta.values);
            }
        }
        if (top) {
            const auto records = vf::dsv41::calib::top_records(model, state);
            vf::dsv41::calib::write_top_records(records, top);
        }
        vf::dsv41::calib::write_window(state, output);
        vf::mx::clear_cache();
    });
}

// Score a window after the last layer against teacher records of the same rows. `out` takes
// the sums bucket, upper, top 1 and top 5 matches, and rows.
int vf_dsv41_calib_score(void* handle, const char* path, const uint8_t* teacher, size_t bytes, double* out,
                         char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        const auto state = vf::dsv41::calib::read_window(path);
        vf::dsv41::calib::StudentScores scores;
        vf::dsv41::calib::score(vf::calib_model(handle), state, {teacher, bytes}, scores);
        out[0] += scores.bucket;
        out[1] += scores.upper;
        out[2] += double(scores.top1);
        out[3] += double(scores.top5);
        out[4] += double(scores.rows);
    });
}

int vf_text_quantization(void* model, const char* name, int group_size, int bits, int mode,
                         char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& state = *static_cast<vf::Model*>(model);
        auto& weights = state.deepseek ? state.deepseek->weights : state.weights;
        weights.overrides.insert_or_assign(name, vf::Quant{group_size, bits});
        weights.modes.insert_or_assign(name, vf::quant_mode(mode));
    });
}

// Move tensors that the load-time converter produced into the model.
int vf_text_adopt_tensors(void* model, void* batch, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& weights = static_cast<vf::Model*>(model)->weights;
        auto& source = static_cast<vf::TensorBatch*>(batch)->tensors;
        for (auto& [name, tensor] : source) {
            vf::insert_tensor(weights, name, std::move(tensor));
        }
        source.clear();
    });
}

// Record the signs of the rotated projection `prefix` (`omlx_oqh`): bit c of `words` is set
// where the sign of input column c is -1.
int vf_text_oqh_mask(void* model, const char* prefix, int block, int cols, const uint32_t* words,
                     size_t count, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& state = *static_cast<vf::Model*>(model);
        if (state.dense_27b) {
            throw std::runtime_error("rotated expert banks need a Flash-Next, Qwen4 MoE, GLM or DeepSeek checkpoint");
        }
        auto& weights = state.deepseek ? state.deepseek->weights : state.weights;
        if (!weights.oqh) {
            weights.oqh = std::make_unique<vf::oqh::Topology>();
        }
        weights.oqh->add(prefix, block, cols, words, count);
    });
}

int vf_text_trellis_codes(void* model, const char* const* prefixes, const uint32_t* widths,
                          size_t count, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& state = *static_cast<vf::Model*>(model);
        if (!state.deepseek) {
            throw std::runtime_error("trellis projections need a DeepSeek checkpoint");
        }
        auto& weights = state.deepseek->weights;
        weights.register_trellis_codes({prefixes, count}, {widths, count});
        weights.finalize_trellis();
    });
}

struct TextShardLoad {
    std::string path;
    std::unordered_map<std::string, vf::Array> source;
};

int vf_text_shard_load_open(int fd, const char* path, void** output,
                            char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto [source, metadata] = vf::mx::load_safetensors(
            std::make_shared<vf::PinnedFdReader>(fd, path), vf::mx::Device::cpu);
        *output = new TextShardLoad{path, std::move(source)};
    });
}

int vf_text_shard_load_step(void* model, void* handle, const char* const* names,
                            const char* const* keys, size_t count, uint64_t* bytes,
                            char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& weights = static_cast<vf::Model*>(model)->weights;
        auto& shard = *static_cast<TextShardLoad*>(handle);
        std::vector<vf::Array> loaded;
        loaded.reserve(count);
        *bytes = 0;
        for (size_t i = 0; i < count; ++i) {
            auto node = shard.source.extract(names[i]);
            if (node.empty()) {
                throw std::runtime_error(std::string("missing indexed tensor ") + names[i] + " in " + shard.path);
            }
            vf::insert_tensor(weights, keys[i], std::move(node.mapped()));
            loaded.push_back(weights.tensors.at(keys[i]));
            *bytes += loaded.back().nbytes();
        }
        materialize_tensors(loaded);
    });
}

void vf_text_shard_load_free(void* handle) noexcept {
    try {
        vf::sync_current_thread_streams();
    } catch (...) {
    }
    delete static_cast<TextShardLoad*>(handle);
}

extern "C" int vf_text_load_packed_head(void* handle, const char* key, int fd, uint64_t byte_offset,
                                        int32_t rows, int32_t cols, const char* path, bool* packed,
                                        char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!handle || !key || fd < 0 || !path || !packed || rows <= 0 || cols <= 0) {
            throw std::invalid_argument("invalid packed head load parameters");
        }
        auto& model = *static_cast<vf::Model*>(handle);
        *packed = model.deepseek
            ? model.deepseek->weights.prepare_packed_head_from_fd(key, fd, byte_offset, rows, cols, path)
            : model.weights.prepare_text_packed_head_from_fd(key, fd, byte_offset, rows, cols, path);
    });
}

int vf_text_load_shard(void* model, int fd, const char* path, const char* const* names,
                       size_t count, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& weights = static_cast<vf::Model*>(model)->weights.tensors;
        auto [source, metadata] = vf::mx::load_safetensors(
            std::make_shared<vf::PinnedFdReader>(fd, path), vf::mx::Device::cpu);
        std::vector<vf::Array> loaded;
        if (count > 0) {
            loaded.reserve(count);
            for (size_t i = 0; i < count; ++i) {
                auto node = source.extract(names[i]);
                if (node.empty()) {
                    throw std::runtime_error(std::string("missing indexed tensor ") + names[i] + " in " + path);
                }
                vf::insert_tensor(static_cast<vf::Model*>(model)->weights, names[i],
                                  std::move(node.mapped()));
                loaded.push_back(weights.at(names[i]));
            }
        } else {
            loaded.reserve(source.size());
            for (auto& [name, array] : source) {
                if (vf::text_name(name, static_cast<vf::Model*>(model)->mtp_requested)) {
                    auto [it, inserted] = weights.emplace(name, vf::ingest_tensor(std::move(array)));
                    if (inserted) {
                        loaded.push_back(it->second);
                    }
                }
            }
        }
        materialize_tensors(loaded);
    });
}

int vf_gguf_load_tensor(void* handle, int fd, uint64_t offset, uint32_t encoding,
                        const int32_t* input, size_t input_rank, const int32_t* output,
                        size_t output_rank, const vf::gguf::Transform* transform,
                        const char* name, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        const auto head = std::string_view(name);
        auto packed = vf::gguf::repack(fd, offset, vf::mx::Shape(input, input + input_rank),
            vf::mx::Shape(output, output + output_rank), vf::gguf::Encoding(encoding),
            head == "lm_head.weight" || head == "language_model.lm_head.weight", *transform);
        vf::gguf::insert(static_cast<vf::Model*>(handle)->weights, name, std::move(packed));
    });
}

int vf_gguf_join(void* handle, const char* target, const char* first, const char* second,
                 bool mla, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& weights = static_cast<vf::Model*>(handle)->weights;
        vf::gguf::combine(weights, target, first, second, mla);
    });
}

int vf_gguf_tie_output(void* handle, const char* head, const char* embedding,
                       char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        vf::gguf::tie_output(static_cast<vf::Model*>(handle)->weights, head, embedding);
    });
}

int vf_gguf_load_i64(void* handle, const char* name, const int64_t* values,
                    int length, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        vf::gguf::insert(static_cast<vf::Model*>(handle)->weights, name,
                        {vf::Array(values, {length}, vf::mx::int64), {}, {}, 0, 0});
    });
}

int vf_gguf_cache_load_open(int fd, const char* path, bool skip_ple, bool skip_embed,
                            const char* skip_head_key, bool* skipped_head,
                            void** output, char* error, size_t capacity) noexcept {
    return vf::call_cache_load(error, capacity, [&] {
        auto cache = std::make_unique<vf::gguf::CacheLoad>(fd, path, skip_ple, skip_embed, skip_head_key);
        *skipped_head = cache->skipped_head;
        *output = cache.release();
    });
}

int vf_gguf_cache_load_step(void* model, void* handle, bool* done, uint64_t* bytes,
                            char* error, size_t capacity) noexcept {
    return vf::call_cache_load(error, capacity, [&] {
        *done = static_cast<vf::gguf::CacheLoad*>(handle)->step(
            static_cast<vf::Model*>(model)->weights, *bytes);
    });
}

void vf_gguf_cache_load_free(void* handle, bool done) noexcept {
    try {
        vf::sync_current_thread_streams();
    } catch (...) {
    }
    delete static_cast<vf::gguf::CacheLoad*>(handle);
    if (!done) {
        try {
            vf::mx::clear_cache();
        } catch (...) {
        }
    }
}

int vf_gguf_cache_save(void* handle, const char* path, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        vf::gguf::save_cache_weights(static_cast<vf::Model*>(handle)->weights, path);
    });
}

int vf_gguf_cache_save_open(void* handle, void** output, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        *output = new vf::gguf::CacheSave(static_cast<vf::Model*>(handle)->weights);
    });
}

int vf_gguf_cache_save_write(void* handle, const char* path, bool (*cancelled)(const void*),
                             const void* cancel_ctx, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        static_cast<const vf::gguf::CacheSave*>(handle)->write(path, cancelled, cancel_ctx);
    });
}

void vf_gguf_cache_save_free(void* handle) noexcept {
    delete static_cast<vf::gguf::CacheSave*>(handle);
}

bool vf_text_model_erase_weight(void* handle, const char* name) noexcept {
    auto& weights = static_cast<vf::Model*>(handle)->weights;
    const std::string_view key(name);
    if (weights.packed_head && key.ends_with(".weight") &&
        key.substr(0, key.size() - 7) == weights.packed_head_key) {
        weights.packed_head.reset();
        weights.packed_head_key.clear();
        weights.text_packed_head = false;
        return true;
    }
    auto& tensors = weights.tensors;
    const auto it = std::find_if(tensors.begin(), tensors.end(),
                                 [name](const auto& entry) { return entry.first == name; });
    if (it == tensors.end()) return false;
    tensors.erase(it);
    return true;
}

void vf_text_model_clear_weights(void* handle) noexcept {
    if (!handle) {
        return;
    }
    try {
        vf::sync_current_thread_streams();
    } catch (...) {
    }
    auto& model = *static_cast<vf::Model*>(handle);
    const uint64_t gen = model.weights.generation;
    vf::glm_kda_prefill::erase_generation(gen);
    vf::glm_kda_decode::erase_generation(gen);
    vf::glm_hc_prefill::erase_generation(gen);
    vf::glm_hc_decode::erase_generation(gen);
    vf::glm53::erase_mla_hoist_generation(gen);
    vf::Weights fresh;
    fresh.defaults = model.weights.defaults;
    fresh.default_mode = model.weights.default_mode;
    fresh.pair_exact_four = model.weights.pair_exact_four;
    model.weights = std::move(fresh);
    if (model.glm) {
        if (model.glm->generation != gen) {
            vf::glm_kda_prefill::erase_generation(model.glm->generation);
            vf::glm_kda_decode::erase_generation(model.glm->generation);
            vf::glm_hc_prefill::erase_generation(model.glm->generation);
            vf::glm_hc_decode::erase_generation(model.glm->generation);
            vf::glm53::erase_mla_hoist_generation(model.glm->generation);
        }
        model.glm->conv.fill(std::nullopt);
        model.glm->absorb_key.fill(std::nullopt);
        model.glm->absorb_value.fill(std::nullopt);
        model.glm->kda_pair_constants.fill(std::nullopt);
        model.glm->experts_ready.fill(false);
        model.glm->generation = model.weights.generation;
    }
    model.mtp_norm_repairs = 0;
    model.glm_nextn.reset();
    model.flash_mtp.reset();
    model.dflash2_model.reset();
    model.dflash2_qwen27_layers.clear();
    model.prefill_gate_up = false;
    try {
        vf::mx::clear_cache();
    } catch (...) {
    }
}

extern "C" uint64_t vf_text_model_weight_bytes(const void* handle) noexcept {
    if (!handle) {
        return 0;
    }
    const auto& model = *static_cast<const vf::Model*>(handle);
    if (model.inkling2) return model.inkling2->weight_bytes();
    if (model.ernie55) return model.ernie55->weight_bytes();
    if (model.nemochonk) return model.nemochonk->weight_bytes();
    if (model.bailing) return model.bailing->weight_bytes();
    if (model.deepseek) {
        return model.deepseek->weight_bytes();
    }
    const auto& weights = model.weights;
    std::unordered_set<std::uintptr_t> seen_ids;
    std::unordered_set<const void*> seen_buffers;
    uint64_t total = weights.packed_head ? weights.packed_head->nbytes() : 0;
    for (const auto& [_, tensor] : weights.tensors) {
        if (!seen_ids.insert(tensor.id()).second) {
            continue;
        }
        if (tensor.is_available() && !tensor.has_primitive()) {
            const void* raw = tensor.buffer().raw_ptr();
            if (raw && !seen_buffers.insert(raw).second) {
                continue;
            }
        }
        total += tensor.nbytes();
    }
    if (model.flash_mtp && model.flash_mtp->draft_head) {
        total += model.flash_mtp->draft_head->bytes;
    }
    if (model.dflash2_model) {
        total += static_cast<uint64_t>(model.dflash2_model->weights.resident_bytes());
    }
    return total;
}

bool vf_text_visit_weight_layout(
    const void* handle, void* state,
    void (*visit)(void*, const char*, const char*, const int32_t*, size_t, uint64_t, int32_t, int32_t)
) noexcept {
    if (!handle || !visit) return false;
    try {
        const auto& model = *static_cast<const vf::Model*>(handle);
        if (model.inkling2 || model.ernie55 || model.bailing || model.nemochonk) return false;
        const auto& weights = model.deepseek ? model.deepseek->weights : model.weights;
        if (const auto& head = weights.packed_head) {
            const auto name = weights.packed_head_key + ".weight";
            const std::array<int32_t, 2> shape{head->n, head->k};
            visit(state, name.c_str(), "PACKED_BF16", shape.data(), shape.size(), head->nbytes(), 0, 0);
        }
        for (const auto& [name, tensor] : weights.tensors) {
            const auto dtype = tensor.dtype();
            const char* encoding = dtype == vf::mx::bfloat16 ? "BF16"
                : dtype == vf::mx::float16 ? "F16"
                : dtype == vf::mx::float32 ? "F32"
                : dtype == vf::mx::uint32 ? "U32"
                : dtype == vf::mx::uint8 ? "U8"
                : dtype == vf::mx::int32 ? "I32" : "other";
            vf::Quant quant{0, 0};
            if (name.ends_with(".weight")) {
                const std::string prefix = name.substr(0, name.size() - 7);
                if (weights.is_iq4_nl(prefix)) {
                    encoding = "IQ4_NL";
                    quant = {32, 4};
                } else if (weights.has(prefix + ".scales")) {
                    encoding = vf::mode_name(weights.mode(prefix));
                    quant = weights.quant(prefix);
                }
            }
            visit(state, name.c_str(), encoding, tensor.shape().data(), tensor.ndim(),
                  tensor.nbytes(), quant.group_size, quant.bits);
        }
        return true;
    } catch (...) {
        return false;
    }
}

static int check_text_model(void* handle, bool prepare_head, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& model = *static_cast<vf::Model*>(handle);
        if (model.deepseek) {
            auto& deepseek = *model.deepseek;
            const auto& cfg = deepseek.config;
            const auto& weights = deepseek.weights;
            const auto check_router = [&](const std::string& base) {
                const auto name = base + ".ffn.gate";
                if (weights.has_trellis_projection(name)) {
                    throw std::runtime_error("unsupported trellis projection " + name);
                }
            };
            const auto check_shared_experts = [&](const std::string& base) {
                if (cfg.shared_experts > 0) {
                    const int intermediate = cfg.moe_inter_dim * cfg.shared_experts;
                    const auto shared = base + ".ffn.shared_experts";
                    vf::check_projection(weights, shared + ".w1", cfg.hidden_size, intermediate);
                    vf::check_projection(weights, shared + ".w3", cfg.hidden_size, intermediate);
                    vf::check_projection(weights, shared + ".w2", intermediate, cfg.hidden_size);
                }
            };
            const auto embed = deepseek.key("embed");
            if (!weights.has_streamed_embedding(embed)) {
                vf::check_projection(weights, embed, cfg.hidden_size, cfg.vocab_size);
            } else if (weights.streamed_embed.vocab_size != cfg.vocab_size ||
                       weights.streamed_embed.hidden_size != cfg.hidden_size) {
                throw std::runtime_error("invalid DeepSeek embedding shape");
            }
            if (const auto* head = weights.packed_projection(deepseek.key("head"))) {
                if (head->k != cfg.hidden_size || head->n != cfg.vocab_size) {
                    throw std::runtime_error("invalid packed DeepSeek head shape");
                }
            } else {
                vf::check_projection(weights, deepseek.key("head"), cfg.hidden_size, cfg.vocab_size);
            }
            vf::check_shape(weights, deepseek.key("norm.weight"), {cfg.hidden_size});
            size_t trellis_banks = 0;
            for (int layer = 0; layer < cfg.num_layers; ++layer) {
                const auto base = deepseek.layer_key(layer);
                check_router(base);
                vf::check_projection(weights, base + ".attn.wq_a", cfg.hidden_size, cfg.q_lora_rank);
                vf::check_projection(weights, base + ".attn.wq_b", cfg.q_lora_rank, cfg.num_heads * cfg.head_dim);
                vf::check_projection(weights, base + ".attn.wkv", cfg.hidden_size, cfg.head_dim);
                vf::check_projection(weights, base + ".attn.wo_a",
                    cfg.num_heads / cfg.o_groups * cfg.head_dim, cfg.o_groups * cfg.o_lora_rank);
                vf::check_projection(weights, base + ".attn.wo_b", cfg.o_groups * cfg.o_lora_rank, cfg.hidden_size);
                if (cfg.is_kv_source(layer)) {
                    const auto compressor = base + ".attn.compressor";
                    vf::check_projection(weights, compressor + ".wkv", cfg.hidden_size, cfg.head_dim);
                    if (cfg.compress_ratio(layer) == 2) {
                        vf::check_projection(weights, compressor + ".wgate", cfg.hidden_size, cfg.head_dim);
                    }
                }
                vf::check_deepseek_indexer(deepseek, layer, base + ".attn");
                const auto experts = base + ".ffn.experts";
                if (const auto* bank = weights.trellis_experts(experts)) {
                    ++trellis_banks;
                    if (weights.rotation(experts)) {
                        throw std::runtime_error("conflicting trellis expert weights for " + experts);
                    }
                    for (const auto* suffix : {".w1", ".w2", ".w3"}) {
                        const auto projection = experts + suffix;
                        if (weights.has(projection + ".weight") || weights.has_trellis_projection(projection)) {
                            throw std::runtime_error("conflicting trellis expert weights for " + projection);
                        }
                    }
                    if (bank->num_experts != cfg.moe_experts || bank->hidden != cfg.hidden_size ||
                        bank->inter != cfg.moe_inter_dim) {
                        throw std::runtime_error("invalid trellis expert dimensions for " + experts);
                    }
                } else {
                    vf::check_projection(weights, experts + ".w1", cfg.hidden_size, cfg.moe_inter_dim, cfg.moe_experts);
                    vf::check_projection(weights, experts + ".w3", cfg.hidden_size, cfg.moe_inter_dim, cfg.moe_experts);
                    vf::check_projection(weights, experts + ".w2", cfg.moe_inter_dim, cfg.hidden_size, cfg.moe_experts);
                }
                check_shared_experts(base);
            }
            if (trellis_banks != weights.trellis_expert_bank_count()) {
                throw std::runtime_error("trellis expert banks must belong to DeepSeek trunk layers");
            }
            if (cfg.has_dspark()) {
                const auto p0 = deepseek.key("mtp.0");
                const int tap_in = static_cast<int>(cfg.dspark_target_layer_ids.size()) * cfg.hidden_size;
                vf::check_projection(weights, p0 + ".main_proj", tap_in, cfg.hidden_size);
                vf::check_shape(weights, p0 + ".main_norm.weight", {cfg.hidden_size});
                for (int s = 0; s < cfg.dspark_num_stages; ++s) {
                    const auto base = deepseek.key("mtp." + std::to_string(s));
                    check_router(base);
                    vf::check_projection(weights, base + ".attn.wq_a", cfg.hidden_size, cfg.q_lora_rank);
                    vf::check_projection(weights, base + ".attn.wq_b", cfg.q_lora_rank, cfg.num_heads * cfg.head_dim);
                    vf::check_projection(weights, base + ".attn.wkv", cfg.hidden_size, cfg.head_dim);
                    vf::check_projection(weights, base + ".attn.wo_a",
                        cfg.num_heads / cfg.o_groups * cfg.head_dim, cfg.o_groups * cfg.o_lora_rank);
                    vf::check_projection(weights, base + ".attn.wo_b", cfg.o_groups * cfg.o_lora_rank, cfg.hidden_size);
                    const auto experts = base + ".ffn.experts";
                    vf::check_projection(weights, experts + ".w1", cfg.hidden_size, cfg.moe_inter_dim,
                                         cfg.dspark_n_routed_experts);
                    vf::check_projection(weights, experts + ".w3", cfg.hidden_size, cfg.moe_inter_dim,
                                         cfg.dspark_n_routed_experts);
                    vf::check_projection(weights, experts + ".w2", cfg.moe_inter_dim, cfg.hidden_size,
                                         cfg.dspark_n_routed_experts);
                    check_shared_experts(base);
                }
                const auto last_p = deepseek.key("mtp." + std::to_string(cfg.dspark_num_stages - 1));
                vf::check_shape(weights, last_p + ".norm.weight", {cfg.hidden_size});
                vf::check_projection(weights, last_p + ".markov_head.embed", cfg.dspark_markov_rank, cfg.vocab_size);
                vf::check_projection(weights, last_p + ".markov_head.head", cfg.dspark_markov_rank, cfg.vocab_size);
                if (weights.has(last_p + ".confidence_head.proj.weight")) {
                    vf::check_projection(weights, last_p + ".confidence_head.proj",
                                         cfg.hidden_size + cfg.dspark_markov_rank, 1);
                }
            }
            if (weights.oqh) {
                vf::check_deepseek_oqh(deepseek);
            }
            for (int layer = 0; layer < cfg.num_layers; ++layer) {
                const auto experts = deepseek.layer_key(layer) + ".ffn.experts";
                const auto* rotation = weights.rotation(experts);
                if (!rotation || rotation->gate == rotation->up) {
                    vf::dsv41_prefill_seg::prewarm(weights, experts, cfg.hidden_size, cfg.swiglu_limit);
                }
            }
            deepseek.weights.prepare_packed_head(deepseek.key("head"));
            (void)vf::dsv41::prewarm_decode(deepseek);
            std::optional<vf::dsv41::EngramTableFormat> engram_table;
            if (model.deepseek_read) {
                engram_table = {static_cast<int>(model.deepseek_engram_bits),
                                static_cast<int>(model.deepseek_engram_group_size)};
            }
            (void)vf::dsv41::prewarm_request(deepseek, model.deepseek_cone, engram_table,
                vf::deepseek_dspark_enabled()
                    ? vf::deepseek_dspark_batch_k(vf::dsv41::MAX_PREFILL_LANES, weights.has_trellis_weights()) : 0);
            return;
        }
        if (model.weights.oqh && model.dense_27b) {
            throw std::runtime_error("rotated expert banks need a Flash-Next, Qwen4 MoE, GLM or DeepSeek checkpoint");
        }
        auto& weights = model.weights;
        weights.has_fast_hot_weights = std::any_of(weights.tensors.begin(), weights.tensors.end(),
            [](const auto& entry) { return entry.first.ends_with(".fast.weight"); });
        if (model.glm) {
            const auto prefix = std::string(vf::glm53::trunk);
            const auto embed = prefix + "embed_tokens";
            if (weights.has_streamed_embedding(embed)) {
                if (weights.streamed_embed.vocab_size != vf::glm53::vocabulary ||
                    weights.streamed_embed.hidden_size != vf::glm53::hidden) {
                    throw std::runtime_error("streamed embedding shape does not match model geometry");
                }
            } else if (!model.glm_embedding) {
                vf::check_projection(weights, embed, vf::glm53::hidden, vf::glm53::vocabulary, 0, true);
            }
            vf::check_projection(weights, "lm_head", vf::glm53::hidden, vf::glm53::vocabulary);
            vf::check_shape(weights, prefix + "norm.weight", {vf::glm53::hidden});
            // NextN aliases take the canonical prefix first, so that the rotated banks are
            // checked before the NextN prewarm runs them.
            if (model.mtp_requested) {
                vf::glm_mtp::canonicalize(model.weights);
            }
            vf::glm53::check_layout(weights, model.mtp_requested);
            if (weights.oqh) {
                vf::check_glm_oqh(model);
            }
            if (model.mtp_requested) {
                auto& nextn = model.glm_nextn.emplace();
                vf::glm_mtp::prepare(model.weights, nextn);
            }
            if (prepare_head) weights.prepare_text_packed_head("lm_head");
            return;
        }
        vf::normalize_qwen_weights(weights, model.dense_27b);
        if (!model.dense_27b) {
            // Without an explicit vf_flash_geometry_config (C callers, tests), recognize
            // Qwen4-35B-A3B by its 4 x 2048 final mixer norm.
            const auto norm = std::string(vf::mixer_name) + ".hc_norm.weight";
            if (model.flash_geom.is_80b() && weights.has(norm) &&
                weights.get(norm).ndim() == 1 &&
                weights.get(norm).shape(0) == vf::FlashGeometry::qwen4_a3b().stream_width()) {
                model.flash_geom = vf::FlashGeometry::qwen4_a3b();
                model.flash_geom.top_k = model.top_k;
                if (model.flash_mtp_experts == vf::experts) {
                    model.flash_mtp_experts = model.flash_geom.experts;
                }
            }
            if (!model.flash_geom.is_80b() && !model.flash_geom.is_a3b()) {
                throw std::runtime_error("unsupported Flash geometry");
            }
            for (auto& src : model.ple_by_layer) {
                if (src) src.head_width = model.flash_geom.ple_head_width;
            }
            for (auto& src : model.ple_standby_by_layer) {
                if (src) src.head_width = model.flash_geom.ple_head_width;
            }
        }
        const int width = model.width();
        if (weights.has_streamed_embedding(vf::embedding_name)) {
            if (weights.streamed_embed.vocab_size != vf::vocabulary ||
                weights.streamed_embed.hidden_size != width) {
                throw std::runtime_error("streamed embedding shape does not match model geometry");
            }
        } else {
            vf::check_projection(weights, vf::embedding_name, width, vf::vocabulary, 0, true);
        }
        vf::check_projection(weights, vf::head_name, width, vf::vocabulary);
        if (model.dense_27b) {
            vf::check_shape(weights, vf::qwen35::norm_name, {width});
            if (model.mtp_requested) {
                vf::check_mtp(model);
                if (!vf::host_verify_readout() && vf::mx::default_device() == vf::mx::Device::gpu) {
                    vf::mx::eval(vf::verify_readout(vf::mx::zeros({2, vf::vocabulary}, vf::mx::bfloat16)));
                }
            }
            for (const auto& layer : model.layers) {
                const auto& prefix = layer.prefix;
                vf::check_attention(weights, layer, width, true);
                vf::check_shape(weights, prefix + ".input_layernorm.weight", {width});
                vf::check_shape(weights, prefix + ".post_attention_layernorm.weight", {width});
                const int intermediate = vf::qwen35::intermediate_size;
                vf::check_projection(weights, prefix + ".mlp.gate_proj", width, intermediate);
                vf::check_projection(weights, prefix + ".mlp.up_proj", width, intermediate);
                vf::check_projection(weights, prefix + ".mlp.down_proj", intermediate, width);
            }
            if (prepare_head) weights.prepare_text_packed_head(vf::head_name);
            vf::prewarm_qwen27_decode(model);
            return;
        }
        const auto& geom = model.flash_geom;
        vf::check_hc(weights, vf::mixer_name, false, geom);
        bool has_resident_ple = false;
        for (size_t i = 0; i < model.layers.size(); ++i) {
            const auto& layer = model.layers[i];
            const auto& prefix = layer.prefix;
            vf::check_hc(weights, prefix + ".attn_hyper_connection", true, geom);
            vf::check_hc(weights, prefix + ".mlp_hyper_connection", true, geom);
            vf::check_attention(weights, layer, width, false, geom);
            if (layer.has_ple) {
                const auto& ple_src = model.ple_source(i);
                vf::check_ple(weights, prefix, ple_src, geom);
                if (!ple_src) {
                    has_resident_ple = true;
                }
            }
            vf::check_flash_moe(weights, prefix, geom.experts, geom);
        }
        if (model.mtp_requested) {
            vf::check_flash_mtp(model);
            if (!vf::host_verify_readout() && vf::mx::default_device() == vf::mx::Device::gpu) {
                vf::mx::eval(vf::verify_readout(vf::mx::zeros({2, vf::vocabulary}, vf::mx::bfloat16)));
            }
        }
        if (weights.oqh) {
            vf::check_oqh(model);
        }
        // Make the resident PLE shards host-addressable at load, so the first request's second
        // decode token does not pay their one-time evaluation.
        if (has_resident_ple && vf::ple_detail::packed_row_enabled() &&
            vf::mx::default_device() == vf::mx::Device::gpu) {
            for (size_t i = 0; i < model.layers.size(); ++i) {
                if (model.layers[i].has_ple && !model.ple_source(i)) {
                    // Evaluates the shard tensors once; sessions then only index them.
                    std::optional<vf::ple_detail::HostShardCache> shards;
                    vf::ple_detail::ensure_host_shards(
                        weights, model.layers[i].prefix + ".ple.ple_embedding.ngram_embedding.shards.",
                        shards);
                }
            }
        }
        model.prefill_gate_up = vf::flash_prefill_moe::available(geom.hidden_size, geom.moe_intermediate);
        // Probe the prefill MoE plan pairs of every routed bank now, so no request probes.
        if (model.prefill_gate_up) {
            for (const auto& layer : model.layers) {
                const auto routed = layer.prefix + ".mlp.switch_mlp";
                const auto* rotation = model.weights.rotation(routed);
                if (!rotation || rotation->up == rotation->gate) {
                    vf::flash_prefill_seg::prewarm(weights, routed, geom.hidden_size, model.top_k);
                }
            }
        }
        vf::qsa_singleton::prewarm(model.mtp_requested);
        vf::qsa_indexed_decode::prewarm(geom.q_heads);
        vf::flash_batch_qsa::prewarm(model.mtp_requested, geom.q_heads);
        vf::prewarm_flash_union_moe(model);
        if (prepare_head) weights.prepare_text_packed_head(vf::head_name);
        vf::prewarm_flash_mtp(model);
    });
}

int vf_text_model_check(void* handle, char* error, size_t capacity) noexcept {
    return check_text_model(handle, true, error, capacity);
}

int vf_text_model_check_gguf(void* handle, char* error, size_t capacity) noexcept {
    return check_text_model(handle, false, error, capacity);
}

int vf_text_model_prepare_gguf_head(void* handle, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& model = *static_cast<vf::Model*>(handle);
        model.weights.prepare_text_packed_head(model.glm ? "lm_head" : vf::head_name);
    });
}

int vf_text_session_new(const void* model, void** output, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        *output = new vf::Session(*static_cast<const vf::Model*>(model), 0);
    });
}

int vf_text_session_new_bounded(const void* model, size_t context_len, void** output,
                                char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        const auto& checkpoint = *static_cast<const vf::Model*>(model);
        if (context_len == 0 || context_len > checkpoint.max_context ||
            context_len > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("invalid native session context length");
        }
        *output = new vf::Session(checkpoint, static_cast<int>(context_len));
    });
}

int vf_text_session_set_context_limit(void* handle, size_t new_limit, size_t consumed,
                                      char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!handle || new_limit > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("invalid session context limit");
        }
        static_cast<vf::Session*>(handle)->set_context_limit(static_cast<int>(new_limit), consumed);
    });
}

struct VfQsaPagedStats {
    uint64_t fault_calls;
    uint64_t fault_cells;
    uint64_t hit_pages;
    uint64_t evictions;
    uint64_t pool_grows;
    uint64_t promoted_pages;
    uint64_t fault_ns;
    uint64_t slot_capacity;
    uint64_t allocated_bytes;
    uint32_t paged_layers;
    uint32_t _pad;
};

extern "C" void vf_text_session_qsa_paged_stats(const void* handle, VfQsaPagedStats* out_stats) noexcept;

void vf_text_session_free(void* session) noexcept {
    // Set VESPERFORGE_QSA_PAGED_STATS=1 to log aggregate QSA paging telemetry on session close.
    static const bool log_stats = [] {
        const char* env = std::getenv("VESPERFORGE_QSA_PAGED_STATS");
        return env && std::strcmp(env, "1") == 0;
    }();
    if (session && log_stats) {
        VfQsaPagedStats stats{};
        vf_text_session_qsa_paged_stats(session, &stats);
        if (stats.paged_layers > 0) {
            std::fprintf(stderr,
                         "qsa_paged_stats layers=%u slots=%llu alloc_bytes=%llu fault_calls=%llu "
                         "fault_cells=%llu hit_pages=%llu evictions=%llu pool_grows=%llu "
                         "promoted_pages=%llu fault_ns=%llu\n",
                         stats.paged_layers,
                         static_cast<unsigned long long>(stats.slot_capacity),
                         static_cast<unsigned long long>(stats.allocated_bytes),
                         static_cast<unsigned long long>(stats.fault_calls),
                         static_cast<unsigned long long>(stats.fault_cells),
                         static_cast<unsigned long long>(stats.hit_pages),
                         static_cast<unsigned long long>(stats.evictions),
                         static_cast<unsigned long long>(stats.pool_grows),
                         static_cast<unsigned long long>(stats.promoted_pages),
                         static_cast<unsigned long long>(stats.fault_ns));
        }
    }
    delete static_cast<vf::Session*>(session);
}

void vf_dsv41_finish_generation_profile(void* handle) noexcept {
    auto& session = *static_cast<vf::Session*>(handle);
    if (session.deepseek) session.deepseek->generation_profile.reset();
}

bool vf_text_session_decode_room(const void* session, size_t rows) noexcept {
    try {
        return vf::decode_room(*static_cast<const vf::Session*>(session), static_cast<int>(rows));
    } catch (...) {
        return false;
    }
}

int vf_text_session_reset(void* handle, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& session = *static_cast<vf::Session*>(handle);
        session.reset();
    });
}

uint64_t vf_text_session_prefill_cohort_id(const void* handle) noexcept {
    const auto& session = *static_cast<const vf::Session*>(handle);
    return session.deepseek ? vf::dsv41::cone_cohort_id(*session.deepseek) : 0;
}

int vf_text_session_savepoint(void* handle, bool single_step, uint64_t* id,
                              char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!handle || !id) {
            throw std::invalid_argument("invalid session savepoint arguments");
        }
        *id = static_cast<vf::Session*>(handle)->savepoint(single_step);
    });
}

int vf_text_session_rollback(void* handle, uint64_t id, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!handle) {
            throw std::invalid_argument("invalid session rollback arguments");
        }
        static_cast<vf::Session*>(handle)->rollback(id);
    });
}

int vf_text_session_commit(void* handle, uint64_t id, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!handle) {
            throw std::invalid_argument("invalid session commit arguments");
        }
        static_cast<vf::Session*>(handle)->commit(id);
    });
}

// Route the next single-lane readout's device scores to slot 0 (exact) or 1 (candidate);
// -1 stops capturing.
int vf_text_session_capture(void* handle, int32_t slot, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!handle || slot < -1 || slot > 1) {
            throw std::invalid_argument("invalid score capture slot");
        }
        static_cast<vf::Session*>(handle)->capture_slot = slot;
    });
}

// Compare the captured exact and candidate readouts on the device and release them.
int vf_text_session_compare(void* handle, uint32_t target, vf::plan_compare::DualStats* out, char* error,
                            size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& session = *static_cast<vf::Session*>(handle);
        if (!out || !session.captured[0] || !session.captured[1]) {
            throw std::invalid_argument("comparison needs an exact and a candidate readout");
        }
        *out = vf::plan_compare::compare(*session.captured[0], *session.captured[1], target);
        session.captured = {};
    });
}

// Compare the captured exact readout (slot 0 on exact_handle) against the candidate readout
// (slot 1 on cand_handle) across two sessions of one model, releasing both slots even on error.
int vf_text_sessions_compare(void* exact_handle, void* cand_handle, uint32_t target,
                             vf::plan_compare::DualStats* out, char* error,
                             size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!exact_handle || !cand_handle || !out) {
            throw std::invalid_argument("invalid two-session comparison arguments");
        }
        auto& exact = *static_cast<vf::Session*>(exact_handle);
        auto& cand = *static_cast<vf::Session*>(cand_handle);
        auto exact_scores = std::move(exact.captured[0]);
        auto cand_scores = std::move(cand.captured[1]);
        exact.captured[0].reset();
        cand.captured[1].reset();
        if (&exact.model != &cand.model) {
            throw std::invalid_argument("compared sessions must belong to the same model");
        }
        if (!exact_scores || !cand_scores) {
            throw std::invalid_argument("comparison needs an exact and a candidate readout");
        }
        *out = vf::plan_compare::compare(*exact_scores, *cand_scores, target);
    });
}

// Read the captured FP32 readout from `slot` (0 or 1) into `out` and release the slot.
int vf_text_session_take_captured(void* handle, int32_t slot, float* out, size_t len,
                                  char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!handle || slot < 0 || slot > 1 || !out) {
            throw std::invalid_argument("invalid captured score readout arguments");
        }
        auto& session = *static_cast<vf::Session*>(handle);
        auto scores = std::move(session.captured[static_cast<size_t>(slot)]);
        session.captured[static_cast<size_t>(slot)].reset();
        if (!scores) {
            throw std::invalid_argument("no captured scores in slot");
        }
        auto flat = vf::mx::contiguous(
            vf::mx::astype(vf::mx::reshape(*scores, {-1}), vf::mx::float32, vf::mx::Device::gpu),
            false, vf::mx::Device::gpu);
        vf::mx::eval(flat);
        if (flat.size() != len) {
            throw std::invalid_argument("captured score buffer size mismatch");
        }
        std::memcpy(out, flat.data<float>(), len * sizeof(float));
    });
}

// Compare the current recurrent states across two sessions of the same model:
// ||S_cand - S_exact|| / ||S_exact||.
int vf_text_sessions_state_distance(void* exact_handle, void* cand_handle, float* out,
                                    char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!exact_handle || !cand_handle || !out) {
            throw std::invalid_argument("invalid two-session state distance arguments");
        }
        auto& exact = *static_cast<vf::Session*>(exact_handle);
        auto& cand = *static_cast<vf::Session*>(cand_handle);
        if (&exact.model != &cand.model) {
            throw std::invalid_argument("compared sessions must belong to the same model");
        }
        std::vector<vf::Array> cand_states;
        vf::visit_recurrent(cand, [&](const vf::Array& state) { cand_states.push_back(state); });
        if (cand_states.empty()) {
            throw std::invalid_argument("model has no recurrent state to compare");
        }
        *out = vf::relative_frobenius_distance(cand_states, exact);
    });
}

// Recurrent-state probes: op 0 keeps the current states in `slot` (handles, no copy), op 1
// writes the relative Frobenius distance ||S_slot - S|| / ||S|| of the current states, op 2
// releases every slot, op 3 checks bit equality against the saved states.
int vf_text_session_state_probe(void* handle, uint32_t op, uint32_t slot, float* out, char* error,
                                size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        constexpr uint32_t max_slots = 64;
        auto& session = *static_cast<vf::Session*>(handle);
        if (op > 3 || slot >= max_slots) {
            throw std::invalid_argument("invalid state probe");
        }
        if (op == 2) {
            session.probes.clear();
            return;
        }
        if (op == 0) {
            if (session.probes.size() <= slot) {
                session.probes.resize(slot + 1);
            }
            auto& states = session.probes[slot];
            states.clear();
            vf::visit_recurrent(session, [&](const vf::Array& state) { states.push_back(state); });
            return;
        }
        if (!out || session.probes.size() <= slot || session.probes[slot].empty()) {
            throw std::invalid_argument("state probe slot is empty");
        }
        if (op == 3) {
            const auto& saved = session.probes[slot];
            size_t index = 0;
            auto equal = vf::Array(true);
            vf::visit_recurrent(session, [&](const vf::Array& state) {
                if (index >= saved.size() || saved[index].dtype() != state.dtype() ||
                    saved[index].shape() != state.shape()) {
                    throw std::invalid_argument("state probe layout changed");
                }
                equal = equal && vf::mx::array_equal(vf::mx::view(saved[index++], vf::mx::uint8),
                                                     vf::mx::view(state, vf::mx::uint8));
            });
            *out = index == saved.size() && equal.item<bool>() ? 1.0f : 0.0f;
            return;
        }
        *out = vf::relative_frobenius_distance(session.probes[slot], session);
    });
}

void vf_text_model_set_routing(void* model, const vf::precision::Routing* routing) noexcept {
    static_cast<vf::Model*>(model)->routing = routing ? *routing : vf::precision::Routing{};
}

// `_p` entry points take the request's precision plan, the call phase (0 prefill, 1 decode)
// where the entry serves both, and an optional health record per lane.
int vf_flash_text_prefill_grouped_p(void* session, const uint32_t* ids, const int32_t* positions,
                                    size_t length, const vf::VisionSpan* spans, size_t span_count,
                                    float* logits, size_t vocab, uint32_t* token_id, uint32_t plan,
                                    vf::precision::Health* health, char* error,
                                    size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& state = *static_cast<vf::Session*>(session);
        vf::precision::Scope scope(vf::call_context(&state.model, plan, vf::precision::Phase::prefill,
                                                    health, 1, &state));
        vf::forward(state, {ids, length}, positions,
                    {spans, span_count}, {logits, logits ? vocab : 0}, vocab, token_id, false, true);
    });
}

int vf_text_forward_p(void* session, const uint32_t* ids, const int32_t* positions, size_t length,
                      const vf::VisionSpan* spans, size_t span_count, float* logits, size_t vocab,
                      uint32_t* token_id, uint32_t plan, uint32_t phase,
                      vf::precision::Health* health, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& state = *static_cast<vf::Session*>(session);
        vf::precision::Scope scope(vf::call_context(&state.model, plan, vf::phase_of(phase), health, 1,
                                                    &state));
        vf::forward(state, {ids, length}, positions,
                    {spans, span_count}, {logits, logits ? vocab : 0}, vocab, token_id);
    });
}
}

extern "C" int vf_text_decode_p(void* session, const uint32_t* ids, const int32_t* positions,
                                size_t length, const vf::VisionSpan* spans, size_t span_count,
                                float* logits, size_t vocab, uint32_t* token_id, uint32_t plan,
                                vf::precision::Health* health, char* error,
                                size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& state = *static_cast<vf::Session*>(session);
        vf::precision::Scope scope(vf::call_context(&state.model, plan, vf::precision::Phase::decode,
                                                    health, 1, &state));
        vf::forward(state, {ids, length}, positions,
                    {spans, span_count}, {logits, logits ? vocab : 0}, vocab, token_id, true);
    });
}

// Route the single-lane readouts of this thread's next forward calls through the stateless
// sampling readout (params: one vf::sampling::Params; mask: `words` = ceil(vocab / 32) words
// when params->flags has the mask bit). A null `params` restores the greedy readout. The
// decode path itself is unchanged, so a sampled lane runs the same trunk as a greedy one.
extern "C" void vf_text_sampled_readout(const vf::sampling::Params* params, const uint32_t* mask,
                                        size_t words, const uint32_t* seen, size_t seen_words) noexcept {
    if (!params) {
        vf::sampled_readout = nullptr;
        vf::sampled_readout_storage = {};
        std::vector<uint32_t>().swap(vf::sampled_readout_mask);
        std::vector<uint32_t>().swap(vf::sampled_readout_seen);
        return;
    }
    vf::sampled_readout_mask.assign(mask, mask + (mask ? words : 0));
    vf::sampled_readout_seen.assign(seen, seen + (seen ? seen_words : 0));
    vf::sampled_readout_storage = {
        *params,
        {vf::sampled_readout_mask.data(), vf::sampled_readout_mask.size()},
        {vf::sampled_readout_seen.data(), vf::sampled_readout_seen.size()},
    };
    vf::sampled_readout = &vf::sampled_readout_storage;
}

extern "C" struct VfPlePrefillLookahead {
    const uint32_t* tokens;
    size_t rows;
};

extern "C" void vf_ple_set_prefill_lookahead(const VfPlePrefillLookahead* lanes,
                                             size_t count) noexcept {
    try {
        if (!lanes || count == 0) {
            vf::g_ple_prefill_lookahead.clear();
            return;
        }
        vf::g_ple_prefill_lookahead.resize(count);
        for (size_t i = 0; i < count; ++i) {
            if (lanes[i].tokens && lanes[i].rows > 0) {
                vf::g_ple_prefill_lookahead[i] = {lanes[i].tokens, lanes[i].rows};
            } else {
                vf::g_ple_prefill_lookahead[i] = {};
            }
        }
    } catch (...) {
        vf::g_ple_prefill_lookahead.clear();
    }
}

// Clear thread-local weight/mask caches holding MLX arrays or heap buffers on unload.
extern "C" void vf_device_purge_tls_caches() noexcept {
    vf::glm53::purge_tls_caches();
    vf::glm_kda_decode::purge_tls_state();
    vf::glm_hc_prefill::purge_tls_state();
    vf::glm_hc_decode::purge_tls_state();
    vf::sampled_readout = nullptr;
    vf::sampled_readout_storage = {};
    std::vector<uint32_t>().swap(vf::sampled_readout_mask);
    std::vector<uint32_t>().swap(vf::sampled_readout_seen);
}

// Terminal tokens of the request running on `session` (see Session::stop_ids).
extern "C" void vf_text_session_set_stops(void* session, const uint32_t* ids, size_t count) noexcept {
    auto& state = *static_cast<vf::Session*>(session);
    state.stop_ids.assign(ids, ids + (ids ? count : 0));
}

// Host FP32 row through the device readout (tests and host-logit callers).
extern "C" int vf_sample_scores_f32(const float* scores, size_t vocab, const vf::sampling::Params* params,
                                    const uint32_t* mask, size_t words, const uint32_t* seen, size_t seen_words,
                                    uint32_t* token, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        namespace mx = vf::mx;
        if (!scores || !params || !token || vocab == 0 || vocab > size_t{std::numeric_limits<int>::max()}) {
            throw std::invalid_argument("invalid sampling readout input");
        }
        vf::set_default_device(mx::Device::gpu);
        const mx::array row(scores, {1, static_cast<int>(vocab)}, mx::float32);
        auto readout = vf::sampling::sample_readout(
            row, {params, 1}, {mask, mask ? words : 0}, {seen, seen ? seen_words : 0});
        mx::eval(readout);
        const auto* out = readout.data<uint32_t>();
        if (!out[0]) {
            throw std::runtime_error("sampling found no finite allowed token");
        }
        *token = out[1];
    });
}

extern "C" int vf_flash_decode_batch_p(const vf::DecodeLane* lanes, size_t count, uint32_t* next,
                                       float* margins, uint32_t plan, vf::precision::Health* health,
                                       char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        vf::precision::Scope scope(vf::call_context(vf::lane_model(lanes, count), plan,
                                                    vf::precision::Phase::decode, health, count));
        vf::decode_lanes({lanes, count}, {next, count}, {margins, margins ? count : 0});
    });
}

static void decode_text_lanes(std::span<const vf::DecodeLane> lanes, std::span<uint32_t> next,
                              std::span<float> margins, const vf::Model* model,
                              const vf::BatchSampling* sample) {
    if (model && model->inkling2) {
        vf::decode_inkling2_lanes(lanes, next, margins, *model, sample);
    } else if (model && model->ernie55) {
        vf::decode_ernie55_lanes(lanes, next, margins, *model, sample);
    } else if (model && model->nemochonk) {
        vf::decode_nemochonk_lanes(lanes, next, margins, *model, sample);
    } else if (model && model->bailing) {
        vf::decode_bailing_lanes(lanes, next, margins, *model, sample);
    } else if (model && model->deepseek) {
        if (!next.data()) {
            throw std::invalid_argument("missing DeepSeek decode output");
        }
        vf::decode_deepseek_lanes(lanes, next, margins, *model, sample);
    } else {
        vf::decode_qwen27_lanes(lanes, next, margins, sample);
    }
}

extern "C" int vf_text_decode_batch_p(const vf::DecodeLane* lanes, size_t count, uint32_t* next,
                                      float* margins, uint32_t plan, vf::precision::Health* health,
                                      char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        const auto* model = vf::lane_model(lanes, count);
        vf::precision::Scope scope(vf::call_context(model, plan, vf::precision::Phase::decode, health, count));
        decode_text_lanes({lanes, count}, {next, count}, {margins, margins ? count : 0}, model, nullptr);
    });
}

extern "C" int vf_text_decode_sampled_batch(const vf::DecodeLane* lanes, size_t count,
                                           const vf::sampling::Params* params, const uint32_t* const* masks,
                                           const size_t* mask_words, const uint32_t* const* seen,
                                           const size_t* seen_words, uint32_t* next, uint8_t* ok,
                                           uint32_t schedule, uint32_t async_interval, uint32_t plan,
                                           char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        const auto* model = vf::lane_model(lanes, count);
        if (!model || count < 2 || count > vf::model_decode_width(model) ||
            !params || !masks || !mask_words || !seen || !seen_words || !next || !ok) {
            throw std::invalid_argument("invalid batch sampling lane buffers");
        }
        vf::precision::Scope scope(vf::call_context(model, plan, vf::precision::Phase::decode, nullptr, count));
        const vf::BatchSampling sample{params, masks, mask_words, seen, seen_words, ok};
        if (model->glm) {
            vf::decode_glm_lanes({lanes, count}, {next, count}, {}, schedule, async_interval, true, &sample);
        } else if (model->dense_27b || model->deepseek || model->bailing || model->inkling2 || model->ernie55 || model->nemochonk) {
            decode_text_lanes({lanes, count}, {next, count}, {}, model, &sample);
        } else {
            vf::decode_lanes({lanes, count}, {next, count}, {}, true, &sample);
        }
    });
}

extern "C" int vf_text_cohort_prefill_p(const VfCohortSegment* segments, size_t count,
                                         uint32_t* seeds, const vf::sampling::Params* params,
                                         const uint32_t* const* masks, const size_t* mask_words,
                                         uint32_t plan, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!segments || count == 0 || !segments[0].session) {
            throw std::invalid_argument("missing prefill cohort");
        }
        const auto& model = static_cast<vf::Session*>(segments[0].session)->model;
        vf::precision::Scope scope(vf::call_context(&model, plan, vf::precision::Phase::prefill,
                                                    nullptr, 0));
        const vf::BatchSampling sample{params, masks, mask_words, nullptr, nullptr, nullptr};
        vf::prefill_cohort(model, {segments, count}, {seeds, seeds ? count : 0}, {}, nullptr,
                           params ? &sample : nullptr);
    });
}

extern "C" bool vf_dsv41_has_bos_sink_guard(const void* handle) noexcept {
    if (!handle) return false;
    const auto& model = *static_cast<const vf::Model*>(handle);
    return model.deepseek && model.deepseek->has_bos_sink_guard;
}

extern "C" void vf_dsv41_session_set_bos_sink_guard(void* handle, bool enabled) noexcept {
    if (!handle) return;
    auto& state = *static_cast<vf::Session*>(handle);
    if (state.model.deepseek && state.deepseek) {
        state.deepseek->bos_sink_guard = enabled && state.model.deepseek->has_bos_sink_guard;
    }
}

extern "C" int vf_dsv41_cohort_prefill_p(
    const VfCohortSegment* segments, const vf::DeepSeekLookahead* lookahead, size_t count,
    uint32_t* seeds, const vf::sampling::Params* params, const uint32_t* const* masks,
    const size_t* mask_words, uint32_t plan, bool (*yield)(void*), void* context, void** paused,
    char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!segments || !lookahead || !count || !segments[0].session || (yield && !paused)) {
            throw std::invalid_argument("missing DeepSeek prefill cohort");
        }
        const auto& model = static_cast<vf::Session*>(segments[0].session)->model;
        if (!model.deepseek) {
            throw std::invalid_argument("DeepSeek cohort needs a DeepSeek model");
        }
        vf::precision::Scope scope(vf::call_context(&model, plan, vf::precision::Phase::prefill, nullptr, 0));
        const vf::BatchSampling sample{params, masks, mask_words, nullptr, nullptr, nullptr};
        const vf::BatchSampling* sample_ptr = params ? &sample : nullptr;
        if (!paused) {
            vf::prefill_cohort(model, {segments, count}, {seeds, seeds ? count : 0}, {lookahead, count},
                               nullptr, sample_ptr);
            return;
        }
        // A failed call drops the trunk, so its sessions need a reset.
        std::unique_ptr<vf::dsv41::PrefillPause> pause(
            static_cast<vf::dsv41::PrefillPause*>(std::exchange(*paused, nullptr)));
        if (!pause) pause = std::make_unique<vf::dsv41::PrefillPause>();
        pause->yield = [&](int) { return yield && yield(context); };
        vf::prefill_cohort(model, {segments, count}, {seeds, seeds ? count : 0}, {lookahead, count},
                           pause.get(), sample_ptr);
        pause->yield = nullptr;
        if (pause->active()) *paused = pause.release();
    });
}

// The first Engram table that the paused chunk of `session` has not read.
extern "C" size_t vf_dsv41_prefill_pause_next_table(const void* paused, const void* session) noexcept {
    return static_cast<const vf::dsv41::PrefillPause*>(paused)->next_engram_table(
        static_cast<const vf::Session*>(session)->deepseek->config);
}

extern "C" void vf_dsv41_prefill_pause_free(void* paused) noexcept {
    delete static_cast<vf::dsv41::PrefillPause*>(paused);
}

extern "C" bool vf_inkling2_dspark_ready(const void* handle) noexcept {
    if (!handle) return false;
    const auto& state = *static_cast<const vf::Session*>(handle);
    return state.inkling2 && state.model.inkling2->mtp && !state.inkling2->dspark_disabled() &&
        state.inkling2->has_last_target_hiddens();
}

extern "C" int vf_inkling2_dspark_step(void* handle, uint32_t token, int32_t max_emit,
                                       uint32_t plan, uint32_t* out, size_t* count,
                                       char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!vf_inkling2_dspark_ready(handle) || max_emit < 1 || !out || !count ||
            (plan & ~(vf::precision::c_verify_nax_sdpa | vf::precision::k_inkling2_rot4_kv)) != vf::precision::exact) {
            throw std::invalid_argument("invalid Inkling 2 DSpark step");
        }
        const bool nax_sdpa =
            (plan & vf::precision::c_verify_nax_sdpa) != 0 && vf::inkling2::nax_sdpa_available();
        auto& state = *static_cast<vf::Session*>(handle);
        auto& session = *state.inkling2;
        const auto& model = *state.model.inkling2;
        vf::inkling2_validate(state, {&token, 1}, nullptr, 1);
        const bool rot4_nax =
            (plan & vf::precision::k_inkling2_rot4_kv) != 0 &&
            vf::inkling2::rot4_kv_available() &&
            vf::mx::metal::is_nax_available() &&
            session.has_rot4_pages();
        const int capacity_rows = state.context_len > 0 ? state.context_len : model.config.max_position_embeddings;
        const int pos_cap = vf::inkling2::inkling2_dspark_pos_cap(session.position(), 1, nax_sdpa, rot4_nax);
        const int row_limit = std::min({max_emit - 1, capacity_rows - session.position() - 1,
                                        model.config.swa_ring_slack - 1});
        const int draft_limit = std::min({model.config.mtp_block_size - 1, row_limit, pos_cap});
        std::array<int32_t, 8> tokens{static_cast<int32_t>(token)};
        const int copied = state.history_copy ? state.history_copy->propose(
            token, session.position(), std::min(row_limit, vf::inkling2::inkling2_copy_cap(session.position(), 1)),
            std::span{tokens}.subspan(1), [&](uint32_t next) { return state.stops(next); }) : 0;
        size_t rows = 1 + static_cast<size_t>(copied);
        if (copied == 0 && draft_limit > 0) {
            const auto draft =
                vf::inkling2::forward_mtp_propose(model, session, tokens[0], vf::precision::exact, draft_limit);
            for (const int32_t next : draft.draft_tokens) {
                if (rows > static_cast<size_t>(draft_limit) || state.stops(static_cast<uint32_t>(next))) break;
                tokens[rows++] = next;
            }
        }
        int accepted = 0;
        if (rows == 1) {
            std::vector<vf::inkling2::Inkling2Session*> lanes{&session};
            out[0] = vf::read_scores(vf::inkling2::forward_decode_batch(model, lanes, {tokens.data(), 1}, plan), {});
            *count = 1;
        } else {
            const auto result = vf::inkling2::forward_mtp_verify(model, session, {tokens.data(), rows}, plan, state.stop_ids);
            for (size_t i = 0; i < result.emitted.size(); ++i) out[i] = static_cast<uint32_t>(result.emitted[i]);
            *count = result.emitted.size();
            accepted = result.accepted_drafts;
        }
        state.settle_draft_step(copied, {tokens.data(), rows}, accepted, *count);
    });
}

extern "C" int vf_inkling2_dspark_batch_step(const vf::CopyBatchLane* lanes, size_t count,
                                             uint32_t plan, vf::dsv41::CopyBatchStep* out,
                                             char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        constexpr size_t max_lanes = 4;
        using vf::dsv41::MAX_COPY_BATCH_EMIT;
        if (!lanes || !out || count < 2 || count > max_lanes || !lanes[0].session ||
            (plan & ~(vf::precision::c_verify_nax_sdpa | vf::precision::k_inkling2_rot4_kv)) != vf::precision::exact) {
            throw std::invalid_argument("invalid Inkling 2 DSpark batch arguments");
        }
        const bool nax_sdpa =
            (plan & vf::precision::c_verify_nax_sdpa) != 0 && vf::inkling2::nax_sdpa_available();
        const bool rot4_plan_nax =
            (plan & vf::precision::k_inkling2_rot4_kv) != 0 &&
            vf::inkling2::rot4_kv_available() &&
            vf::mx::metal::is_nax_available();
        const auto& model = lanes[0].session->model;
        if (!model.inkling2) {
            throw std::invalid_argument("Inkling 2 DSpark batch requires an Inkling 2 model");
        }
        const auto& inkling = *model.inkling2;

        std::array<std::array<int32_t, MAX_COPY_BATCH_EMIT>, max_lanes> tokens{};
        std::array<size_t, max_lanes> rows{};
        std::array<bool, max_lanes> lane_dspark_ready{};
        std::array<int, max_lanes> lane_draft_limit{};
        std::array<int, max_lanes> copied{};
        std::array<vf::inkling2::PrefillLane, max_lanes> verify_lanes{};
        std::array<std::span<const uint32_t>, max_lanes> lane_stops{};
        std::vector<size_t> propose_indices;
        std::vector<vf::inkling2::MtpProposeLane> propose_lanes;
        propose_indices.reserve(count);
        propose_lanes.reserve(count);
        const int per_lane_row_cap = static_cast<int>(16 / count);
        int batch_max_pos = 0;
        bool batch_rot4_nax = rot4_plan_nax;

        for (size_t i = 0; i < count; ++i) {
            const auto& lane = lanes[i];
            if (!lane.session || &lane.session->model != &model || !lane.session->inkling2 ||
                lane.max_emit < 1 ||
                std::any_of(lanes, lanes + i, [&](const auto& earlier) {
                    return earlier.session == lane.session;
                })) {
                throw std::invalid_argument("invalid Inkling 2 DSpark batch lane");
            }
            auto& state = *lane.session;
            vf::inkling2_validate(state, {&lane.token, 1}, nullptr, 1);
            batch_max_pos = std::max(batch_max_pos, state.inkling2->position());
            if (!state.inkling2->has_rot4_pages()) {
                batch_rot4_nax = false;
            }
        }
        const int batch_pos_cap =
            vf::inkling2::inkling2_dspark_pos_cap(
                batch_max_pos, static_cast<int>(count), nax_sdpa, batch_rot4_nax);
        const int batch_copy_cap = vf::inkling2::inkling2_copy_cap(batch_max_pos, static_cast<int>(count));

        for (size_t i = 0; i < count; ++i) {
            const auto& lane = lanes[i];
            auto& state = *lane.session;
            auto& session = *state.inkling2;

            tokens[i][0] = static_cast<int32_t>(lane.token);
            rows[i] = 1;
            const bool ready = vf_inkling2_dspark_ready(lane.session);
            lane_dspark_ready[i] = ready;
            if (ready && lane.max_emit >= 2) {
                const int capacity_rows =
                    state.context_len > 0 ? state.context_len : inkling.config.max_position_embeddings;
                const int row_limit = std::min({
                    lane.max_emit - 1,
                    per_lane_row_cap - 1,
                    capacity_rows - session.position() - 1,
                    inkling.config.swa_ring_slack - 1,
                    MAX_COPY_BATCH_EMIT - 1,
                });
                if (state.history_copy) {
                    copied[i] = state.history_copy->propose(
                        lane.token, session.position(), std::min(row_limit, batch_copy_cap),
                        std::span{tokens[i]}.subspan(1), [&](uint32_t next) { return state.stops(next); });
                    rows[i] += static_cast<size_t>(copied[i]);
                }
                const int draft_limit = std::min({inkling.config.mtp_block_size - 1, row_limit, batch_pos_cap});
                if (copied[i] == 0 && draft_limit > 0) {
                    lane_draft_limit[i] = draft_limit;
                    propose_indices.push_back(i);
                    propose_lanes.push_back({&session, tokens[i][0], draft_limit});
                }
            }
        }

        const char* batch_propose_env = std::getenv("VESPERFORGE_INKLING2_BATCH_PROPOSE");
        const bool batch_propose = !batch_propose_env || std::string_view(batch_propose_env) != "0";
        if (batch_propose && propose_lanes.size() >= 2) {
            const auto drafts = vf::inkling2::forward_mtp_propose_batch(inkling, propose_lanes, vf::precision::exact);
            for (size_t p = 0; p < propose_indices.size(); ++p) {
                const size_t i = propose_indices[p];
                const auto& state = *lanes[i].session;
                for (const int32_t next : drafts[p].draft_tokens) {
                    if (rows[i] > static_cast<size_t>(lane_draft_limit[i]) ||
                        state.stops(static_cast<uint32_t>(next))) {
                        break;
                    }
                    tokens[i][rows[i]++] = next;
                }
            }
        } else {
            for (size_t p = 0; p < propose_indices.size(); ++p) {
                const size_t i = propose_indices[p];
                const auto& state = *lanes[i].session;
                const auto draft = vf::inkling2::forward_mtp_propose(
                    inkling, *state.inkling2, tokens[i][0], vf::precision::exact, lane_draft_limit[i]);
                for (const int32_t next : draft.draft_tokens) {
                    if (rows[i] > static_cast<size_t>(lane_draft_limit[i]) ||
                        state.stops(static_cast<uint32_t>(next))) {
                        break;
                    }
                    tokens[i][rows[i]++] = next;
                }
            }
        }

        for (size_t i = 0; i < count; ++i) {
            auto& state = *lanes[i].session;
            verify_lanes[i] = {&*state.inkling2, {tokens[i].data(), rows[i]}};
            lane_stops[i] = state.stop_ids;
        }

        std::vector<vf::inkling2::MtpVerifyResult> results;
        try {
            results = vf::inkling2::forward_mtp_verify_batch(
                inkling, {verify_lanes.data(), count}, plan, {}, {lane_stops.data(), count});
        } catch (const std::runtime_error& err) {
            if (std::string_view(err.what()).find("non-finite") != std::string_view::npos) {
                for (size_t i = 0; i < count; ++i) {
                    out[i] = {};
                    out[i].nonfinite = true;
                }
                return;
            }
            throw;
        }

        for (size_t i = 0; i < count; ++i) {
            const auto& res = results[i];
            auto& step = out[i];
            step = {};
            for (size_t k = 0; k < res.emitted.size(); ++k) {
                step.emitted[k] = static_cast<uint32_t>(res.emitted[k]);
            }
            step.count = static_cast<uint32_t>(res.emitted.size());
            step.drafted = static_cast<uint32_t>(rows[i] - 1);
            step.accepted = static_cast<uint32_t>(res.accepted_drafts);
            step.nonfinite = false;

            lanes[i].session->settle_draft_step(copied[i], {tokens[i].data(), rows[i]}, res.accepted_drafts,
                                                step.count, lane_dspark_ready[i]);
        }
    });
}

static void validate_inkling2_sampled_params(const vf::sampling::Params& sample) {
    if (!std::isfinite(sample.temperature) || !(sample.temperature > 0.0f)) {
        throw std::invalid_argument("Inkling 2 sampled DSpark step requires finite positive temperature");
    }
    if ((sample.flags & vf::sampling::flag_mask) != 0) {
        throw std::invalid_argument("Inkling 2 sampled DSpark step does not support grammar masks");
    }
    if ((sample.flags & vf::sampling::flag_seen) != 0 ||
        !std::isfinite(sample.presence_penalty) || sample.presence_penalty != 0.0f) {
        throw std::invalid_argument("Inkling 2 sampled DSpark step does not support presence penalty");
    }
}

extern "C" int vf_inkling2_dspark_sampled_step(void* handle,
                                               uint32_t token,
                                               int32_t max_emit,
                                               uint32_t plan,
                                               const vf::sampling::Params* sample,
                                               bool allow_dspark,
                                               uint32_t* out,
                                               size_t* count,
                                               size_t* out_verify_rows,
                                               char* error,
                                               size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!handle || !vf_inkling2_dspark_ready(handle) || max_emit < 1 || !sample ||
            !out || !count || !out_verify_rows) {
            throw std::invalid_argument("invalid Inkling 2 sampled DSpark step arguments");
        }
        auto& state = *static_cast<vf::Session*>(handle);
        auto& session = *state.inkling2;
        const auto& model = *state.model.inkling2;
        vf::precision::Scope scope(vf::call_context(&state.model, plan, vf::precision::Phase::decode,
                                                    nullptr, 1));
        const auto effective_plan = vf::precision::current().effective();
        if (effective_plan != vf::precision::exact) {
            throw std::invalid_argument("Inkling 2 sampled DSpark step requires an exact decode plan");
        }
        validate_inkling2_sampled_params(*sample);
        vf::inkling2_validate(state, {&token, 1}, nullptr, 1);

        const int capacity_rows = state.context_len > 0 ? state.context_len : model.config.max_position_embeddings;
        const int pos_cap = vf::inkling2::inkling2_dspark_pos_cap(session.position(), 1, false);
        const int row_limit = std::min({max_emit - 1, capacity_rows - session.position() - 1,
                                        model.config.swa_ring_slack - 1});
        const int draft_limit = allow_dspark
            ? std::min({model.config.mtp_block_size - 1, row_limit, pos_cap})
            : 0;
        std::array<int32_t, 8> tokens{static_cast<int32_t>(token)};
        size_t rows = 1;
        std::vector<vf::Array> draft_q_probs;
        if (draft_limit > 0) {
            auto draft = vf::inkling2::forward_mtp_propose(
                model, session, tokens[0], vf::precision::exact, draft_limit, sample);
            draft_q_probs.reserve(draft.draft_q_probs.size());
            for (size_t idx = 0; idx < draft.draft_tokens.size() && idx < draft.draft_q_probs.size(); ++idx) {
                if (rows > static_cast<size_t>(draft_limit)) {
                    break;
                }
                const int32_t next = draft.draft_tokens[idx];
                tokens[rows++] = next;
                draft_q_probs.push_back(std::move(draft.draft_q_probs[idx]));
                if (state.stops(static_cast<uint32_t>(next))) {
                    break;
                }
            }
        }
        *out_verify_rows = rows;
        const auto result = vf::inkling2::forward_mtp_verify_sampled(
            model, session, {tokens.data(), rows}, draft_q_probs, *sample, max_emit,
            vf::precision::exact, state.stop_ids);
        if (result.nonfinite) {
            *count = 0;
            return;
        }
        for (size_t i = 0; i < result.emitted.size(); ++i) {
            out[i] = static_cast<uint32_t>(result.emitted[i]);
        }
        *count = result.emitted.size();
        state.settle_draft_step(0, {tokens.data(), rows}, result.accepted_drafts, *count, allow_dspark);
    });
}

extern "C" int vf_inkling2_dspark_batch_sampled_step(const vf::SampledCopyBatchLane* lanes,
                                                     size_t count,
                                                     uint32_t plan,
                                                     bool allow_dspark,
                                                     vf::dsv41::CopyBatchStep* out,
                                                     char* error,
                                                     size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        constexpr size_t max_lanes = 4;
        using vf::dsv41::MAX_COPY_BATCH_EMIT;
        if (!lanes || !out || count < 2 || count > max_lanes || !lanes[0].session) {
            throw std::invalid_argument("invalid Inkling 2 sampled DSpark batch arguments");
        }
        const auto& model = lanes[0].session->model;
        if (!model.inkling2) {
            throw std::invalid_argument("Inkling 2 sampled DSpark batch requires an Inkling 2 model");
        }
        vf::precision::Scope scope(vf::call_context(&model, plan, vf::precision::Phase::decode,
                                                    nullptr, count));
        const auto effective_plan = vf::precision::current().effective();
        if (effective_plan != vf::precision::exact) {
            throw std::invalid_argument("Inkling 2 sampled DSpark batch requires an exact decode plan");
        }
        const auto& inkling = *model.inkling2;

        std::array<std::array<int32_t, MAX_COPY_BATCH_EMIT>, max_lanes> tokens{};
        std::array<size_t, max_lanes> rows{};
        std::array<bool, max_lanes> lane_dspark_ready{};
        std::array<int, max_lanes> lane_draft_limit{};
        std::array<std::vector<vf::Array>, max_lanes> lane_q_probs;
        std::array<vf::inkling2::MtpSampledVerifyLane, max_lanes> verify_lanes{};
        std::vector<size_t> propose_indices;
        std::vector<vf::inkling2::MtpProposeLane> propose_lanes;
        propose_indices.reserve(count);
        propose_lanes.reserve(count);
        const int per_lane_row_cap = static_cast<int>(16 / count);
        int batch_max_pos = 0;

        for (size_t i = 0; i < count; ++i) {
            const auto& lane = lanes[i];
            if (!lane.session || &lane.session->model != &model || !lane.session->inkling2 ||
                lane.max_emit < 1 ||
                std::any_of(lanes, lanes + i, [&](const auto& earlier) {
                    return earlier.session == lane.session;
                })) {
                throw std::invalid_argument("invalid Inkling 2 sampled DSpark batch lane");
            }
            validate_inkling2_sampled_params(lane.sample);
            auto& state = *lane.session;
            vf::inkling2_validate(state, {&lane.token, 1}, nullptr, 1);
            batch_max_pos = std::max(batch_max_pos, state.inkling2->position());
        }
        const int batch_pos_cap =
            vf::inkling2::inkling2_dspark_pos_cap(batch_max_pos, static_cast<int>(count), false);

        for (size_t i = 0; i < count; ++i) {
            const auto& lane = lanes[i];
            auto& state = *lane.session;
            auto& session = *state.inkling2;

            tokens[i][0] = static_cast<int32_t>(lane.token);
            rows[i] = 1;
            const bool ready = vf_inkling2_dspark_ready(lane.session);
            lane_dspark_ready[i] = ready;
            if (allow_dspark && ready && lane.max_emit >= 2) {
                const int capacity_rows =
                    state.context_len > 0 ? state.context_len : inkling.config.max_position_embeddings;
                const int row_limit = std::min({
                    lane.max_emit - 1,
                    per_lane_row_cap - 1,
                    capacity_rows - session.position() - 1,
                    inkling.config.swa_ring_slack - 1,
                    MAX_COPY_BATCH_EMIT - 1,
                });
                const int draft_limit = std::min({inkling.config.mtp_block_size - 1, row_limit, batch_pos_cap});
                if (draft_limit > 0) {
                    lane_draft_limit[i] = draft_limit;
                    propose_indices.push_back(i);
                    propose_lanes.push_back({&session, tokens[i][0], draft_limit, &lane.sample});
                }
            }
        }

        const char* batch_propose_env = std::getenv("VESPERFORGE_INKLING2_BATCH_PROPOSE");
        const bool batch_propose = !batch_propose_env || std::string_view(batch_propose_env) != "0";
        if (batch_propose && propose_lanes.size() >= 2) {
            auto drafts = vf::inkling2::forward_mtp_propose_batch(inkling, propose_lanes, vf::precision::exact);
            for (size_t p = 0; p < propose_indices.size(); ++p) {
                const size_t i = propose_indices[p];
                const auto& state = *lanes[i].session;
                auto& draft = drafts[p];
                lane_q_probs[i].reserve(draft.draft_q_probs.size());
                for (size_t idx = 0; idx < draft.draft_tokens.size() && idx < draft.draft_q_probs.size(); ++idx) {
                    if (rows[i] > static_cast<size_t>(lane_draft_limit[i])) {
                        break;
                    }
                    const int32_t next = draft.draft_tokens[idx];
                    tokens[i][rows[i]++] = next;
                    lane_q_probs[i].push_back(std::move(draft.draft_q_probs[idx]));
                    if (state.stops(static_cast<uint32_t>(next))) {
                        break;
                    }
                }
            }
        } else {
            for (size_t p = 0; p < propose_indices.size(); ++p) {
                const size_t i = propose_indices[p];
                const auto& state = *lanes[i].session;
                auto draft = vf::inkling2::forward_mtp_propose(
                    inkling, *state.inkling2, tokens[i][0], vf::precision::exact,
                    lane_draft_limit[i], &lanes[i].sample);
                lane_q_probs[i].reserve(draft.draft_q_probs.size());
                for (size_t idx = 0; idx < draft.draft_tokens.size() && idx < draft.draft_q_probs.size(); ++idx) {
                    if (rows[i] > static_cast<size_t>(lane_draft_limit[i])) {
                        break;
                    }
                    const int32_t next = draft.draft_tokens[idx];
                    tokens[i][rows[i]++] = next;
                    lane_q_probs[i].push_back(std::move(draft.draft_q_probs[idx]));
                    if (state.stops(static_cast<uint32_t>(next))) {
                        break;
                    }
                }
            }
        }

        for (size_t i = 0; i < count; ++i) {
            auto& state = *lanes[i].session;
            verify_lanes[i] = {
                &*state.inkling2,
                {tokens[i].data(), rows[i]},
                lane_q_probs[i],
                lanes[i].sample,
                lanes[i].max_emit,
                state.stop_ids,
            };
        }

        const auto results = vf::inkling2::forward_mtp_verify_sampled_batch(
            inkling, {verify_lanes.data(), count}, vf::precision::exact);
        const bool any_nonfinite = std::any_of(
            results.begin(), results.end(), [](const auto& res) { return res.nonfinite; });
        if (any_nonfinite) {
            for (size_t i = 0; i < count; ++i) {
                out[i] = {};
                out[i].drafted = static_cast<uint32_t>(rows[i] - 1);
                out[i].nonfinite = true;
            }
            return;
        }

        for (size_t i = 0; i < count; ++i) {
            const auto& res = results[i];
            auto& step = out[i];
            step = {};
            for (size_t k = 0; k < res.emitted.size(); ++k) {
                step.emitted[k] = static_cast<uint32_t>(res.emitted[k]);
            }
            step.count = static_cast<uint32_t>(res.emitted.size());
            step.drafted = static_cast<uint32_t>(rows[i] - 1);
            step.accepted = static_cast<uint32_t>(res.accepted_drafts);
            step.nonfinite = false;

            lanes[i].session->settle_draft_step(0, {tokens[i].data(), rows[i]}, res.accepted_drafts,
                                                step.count, allow_dspark && lane_dspark_ready[i]);
        }
    });
}

extern "C" void vf_inkling2_dspark_stats(const void* handle, uint64_t* out) noexcept {
    if (!out) return;
    std::fill_n(out, 6, uint64_t{0});
    if (!handle) return;
    const auto& state = *static_cast<const vf::Session*>(handle);
    if (!state.inkling2) return;
    const auto& stats = state.dspark_stats;
    out[0] = stats.steps;
    out[1] = stats.draft_tokens;
    out[2] = stats.accepted;
    out[3] = stats.committed;
    out[5] = state.model.inkling2->mtp ? 1 : 0;
}

extern "C" void vf_history_copy_stats(const void* handle, uint64_t* out) noexcept {
    const auto& copy = static_cast<const vf::Session*>(handle)->history_copy;
    const auto stats = copy ? copy->stats : vf::HistoryCopyStats{};
    out[0] = stats.steps;
    out[1] = stats.draft_tokens;
    out[2] = stats.accepted;
    out[3] = stats.committed;
}

extern "C" bool vf_ernie55_dspark_ready(const void* handle) noexcept {
    if (!handle) return false;
    const auto& state = *static_cast<const vf::Session*>(handle);
    return state.ernie55 && state.model.ernie55->dspark && state.ernie55->dspark_ready();
}

// Verify the history copies or DSpark drafts of one to four lanes in one trunk pass. Lanes without
// a history copy run batched DSpark proposal across active lanes. A step without any draft is a
// plain batched decode.
static void ernie55_draft_step(std::span<const vf::CopyBatchLane> lanes, uint32_t plan,
                               vf::dsv41::CopyBatchStep* out) {
    using vf::dsv41::MAX_COPY_BATCH_EMIT;
    vf::precision::check(plan);
    const auto decode_plan = vf::precision::for_phase(plan, vf::precision::Phase::decode);
    if (lanes.empty() || lanes.size() > 4 || !lanes[0].session || !out ||
        decode_plan != vf::precision::exact || (plan & ~vf::precision::c_ernie55_prefill) != 0) {
        throw std::invalid_argument("invalid ERNIE 5.5 draft step");
    }
    const auto& owner = lanes[0].session->model;
    for (size_t i = 0; i < lanes.size(); ++i) {
        const auto* state = lanes[i].session;
        if (!state || &state->model != &owner || !vf_ernie55_dspark_ready(state) || lanes[i].max_emit < 1 ||
            std::any_of(lanes.begin(), lanes.begin() + i,
                        [&](const auto& earlier) { return earlier.session == state; })) {
            throw std::invalid_argument("invalid ERNIE 5.5 draft step lane");
        }
        vf::ernie55_validate(*state, {&lanes[i].token, 1}, nullptr, 1);
    }
    const auto& model = *owner.ernie55;
    const bool draft_exact_lanes = (plan & vf::precision::c_ernie55_prefill) == 0;
    std::array<std::array<int32_t, MAX_COPY_BATCH_EMIT>, 4> tokens{};
    std::array<size_t, 4> row_counts{};
    std::array<int, 4> draft_limits{};
    std::array<int, 4> copied{};
    std::array<bool, 4> dspark_proposed{};
    std::vector<size_t> propose_indices;
    std::vector<vf::ernie55::DsparkProposeLane> propose_lanes;
    propose_indices.reserve(lanes.size());
    propose_lanes.reserve(lanes.size());

    for (size_t i = 0; i < lanes.size(); ++i) {
        auto& state = *lanes[i].session;
        const auto& session = *state.ernie55;
        const int capacity_rows = state.context_len > 0 ? state.context_len : model.config.max_position_embeddings;
        const int row_limit = std::min({lanes[i].max_emit - 1, capacity_rows - session.position() - 1,
                                        vf::ernie55::kDefaultSwaSlack - 1, MAX_COPY_BATCH_EMIT - 1});
        const int draft_limit = std::min(model.config.dspark_block_size, row_limit);
        draft_limits[i] = draft_limit;
        tokens[i][0] = static_cast<int32_t>(lanes[i].token);
        if (state.history_copy) {
            copied[i] = state.history_copy->propose(
                lanes[i].token, session.position(),
                std::min(draft_limit, vf::ernie55::ernie55_copy_cap(static_cast<int>(lanes.size()))),
                std::span{tokens[i]}.subspan(1), [&](uint32_t next) { return state.stops(next); });
        }
        row_counts[i] = 1 + static_cast<size_t>(copied[i]);
        if (copied[i] == 0 && draft_limit > 0) {
            if (lanes.size() == 1) {
                dspark_proposed[i] = true;
                const auto opts = vf::ernie55::dspark_probe_options(draft_limit, draft_exact_lanes);
                const auto draft = vf::ernie55::propose_dspark_block(
                    model.config, *model.dspark, model.embed_tokens, model.lm_head,
                    model.config.use_multimax ? &model.multimax : nullptr,
                    *session.dspark_state, lanes[i].token, opts, &model.streamed_embed);
                for (const uint32_t next : draft.draft_tokens) {
                    if (row_counts[i] > static_cast<size_t>(draft_limit) || state.stops(next)) break;
                    tokens[i][row_counts[i]++] = static_cast<int32_t>(next);
                }
            } else if (vf::ernie55::ernie55_batch_propose_enabled()) {
                dspark_proposed[i] = true;
                const auto opts = vf::ernie55::dspark_probe_options(draft_limit, /*exact_lanes=*/true);
                propose_indices.push_back(i);
                propose_lanes.push_back({&*session.dspark_state, lanes[i].token, opts});
            }
        }
    }
    if (!propose_lanes.empty()) {
        const auto drafts = vf::ernie55::propose_dspark_block_batch(
            model.config, *model.dspark, model.embed_tokens, model.lm_head,
            model.config.use_multimax ? &model.multimax : nullptr, propose_lanes,
            &model.streamed_embed);
        for (size_t p = 0; p < propose_indices.size(); ++p) {
            const size_t i = propose_indices[p];
            const auto& state = *lanes[i].session;
            for (const uint32_t next : drafts[p].draft_tokens) {
                if (row_counts[i] > static_cast<size_t>(draft_limits[i]) || state.stops(next)) break;
                tokens[i][row_counts[i]++] = static_cast<int32_t>(next);
            }
        }
    }
    std::vector<vf::ernie55::VerifyLane> verify;
    verify.reserve(lanes.size());
    for (size_t i = 0; i < lanes.size(); ++i) {
        auto& state = *lanes[i].session;
        verify.push_back({&*state.ernie55, {tokens[i].data(), row_counts[i]}, state.stop_ids});
    }
    if (std::all_of(verify.begin(), verify.end(), [](const auto& lane) { return lane.tokens.size() == 1; })) {
        std::array<vf::ernie55::Ernie55Session*, 4> sessions{};
        std::array<int32_t, 4> inputs{};
        std::array<uint32_t, 4> next{};
        for (size_t i = 0; i < lanes.size(); ++i) {
            sessions[i] = verify[i].session;
            inputs[i] = tokens[i][0];
        }
        const auto scores = vf::ernie55::forward_decode_batch(
            model, {sessions.data(), lanes.size()}, {inputs.data(), lanes.size()}, decode_plan, draft_exact_lanes);
        vf::read_batch_scores(scores, {next.data(), lanes.size()}, {},
                              [](const auto&... outputs) { vf::mx::eval(outputs...); },
                              model.config.vocab_size, "ERNIE 5.5");
        for (size_t i = 0; i < lanes.size(); ++i) {
            out[i] = {};
            out[i].emitted[0] = next[i];
            out[i].count = 1;
            lanes[i].session->settle_draft_step(0, verify[i].tokens, 0, 1, dspark_proposed[i]);
        }
        return;
    }
    const auto results = vf::ernie55::forward_dspark_verify(model, verify, decode_plan, draft_exact_lanes);
    for (size_t i = 0; i < lanes.size(); ++i) {
        const auto& result = results[i];
        auto& step = out[i];
        step = {};
        std::copy(result.emitted_tokens.begin(), result.emitted_tokens.end(), step.emitted.begin());
        step.count = static_cast<uint32_t>(result.emitted_tokens.size());
        step.drafted = static_cast<uint32_t>(verify[i].tokens.size() - 1);
        step.accepted = static_cast<uint32_t>(result.accepted_drafts);
        lanes[i].session->settle_draft_step(copied[i], verify[i].tokens, result.accepted_drafts, step.count,
                                            dspark_proposed[i]);
    }
}

extern "C" int vf_ernie55_dspark_step(void* handle, uint32_t token, int32_t max_emit,
                                      uint32_t plan, uint32_t* out, size_t* count,
                                      char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!out || !count) throw std::invalid_argument("invalid ERNIE 5.5 DSpark step");
        const vf::CopyBatchLane lane{static_cast<vf::Session*>(handle), token, max_emit};
        vf::dsv41::CopyBatchStep step;
        ernie55_draft_step({&lane, 1}, plan, &step);
        std::copy_n(step.emitted.begin(), step.count, out);
        *count = step.count;
    });
}

extern "C" int vf_ernie55_dspark_batch_step(const vf::CopyBatchLane* lanes, size_t count,
                                            uint32_t plan, vf::dsv41::CopyBatchStep* out,
                                            char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] { ernie55_draft_step({lanes, lanes ? count : 0}, plan, out); });
}

extern "C" void vf_ernie55_dspark_stats(const void* handle, uint64_t* out) noexcept {
    if (!out) return;
    std::fill_n(out, 6, uint64_t{0});
    if (!handle) return;
    const auto& state = *static_cast<const vf::Session*>(handle);
    if (!state.ernie55) return;
    const auto& stats = state.dspark_stats;
    out[0] = stats.steps;
    out[1] = stats.draft_tokens;
    out[2] = stats.accepted;
    out[3] = stats.committed;
    out[5] = state.model.ernie55->dspark ? 1 : 0;
}

extern "C" int vf_dsv41_dspark_batch_k(size_t width, bool trellis) noexcept {
    return vf::deepseek_dspark_batch_k(width, trellis);
}

extern "C" bool vf_dsv41_copy_ready(const void* session_handle, bool allow_dspark) noexcept {
    if (!session_handle) {
        return false;
    }
    const auto& state = *static_cast<const vf::Session*>(session_handle);
    if (!state.model.deepseek.has_value() || !state.deepseek.has_value() ||
        state.deepseek->active_step.has_value() || state.deepseek->is_multimodal()) {
        return false;
    }
    const bool copy_on = state.deepseek_copy.has_value() && vf::deepseek_copy_draft_k() != 0;
    const bool dspark_on = state.model.deepseek->config.has_dspark() &&
                           vf::deepseek_dspark_maintain(*state.model.deepseek) &&
                           state.deepseek->dspark_warm();
    return copy_on || (allow_dspark && dspark_on);
}

extern "C" void vf_dsv41_dspark_stats(const void* session_handle, uint64_t* out) noexcept {
    if (!out) {
        return;
    }
    if (!session_handle) {
        std::fill_n(out, 6, uint64_t{0});
        return;
    }
    const auto& state = *static_cast<const vf::Session*>(session_handle);
    const auto& s = state.deepseek_dspark_stats;
    out[0] = s.steps;
    out[1] = s.draft_tokens;
    out[2] = s.accepted;
    out[3] = s.committed;
    out[4] = s.copy_short_circuits;
    out[5] = (state.model.deepseek && state.model.deepseek->config.has_dspark()) ? 1u : 0u;
}

extern "C" uint64_t vf_dsv41_nax_sparse_prefill_calls() noexcept {
    return vf::dsv41::nax_sparse_prefill_calls().load(std::memory_order_relaxed);
}

extern "C" void vf_dsv41_indexer_shard_stats(uint64_t* out) noexcept {
    if (!out) return;
    for (int i = 0; i < 2; ++i) {
        const auto& stats = vf::dsv41::indexer_shard_stats(i != 0);
        out[2 * i] = stats.calls.load(std::memory_order_relaxed);
        out[2 * i + 1] = stats.rows.load(std::memory_order_relaxed);
    }
}

extern "C" void vf_dsv41_copy_stats(const void* session_handle, uint64_t* out) noexcept {
    if (!out) {
        return;
    }
    if (!session_handle) {
        std::fill_n(out, 5, uint64_t{0});
        return;
    }
    const auto& s = static_cast<const vf::Session*>(session_handle)->deepseek_copy_stats;
    out[0] = s.steps;
    out[1] = s.draft_steps;
    out[2] = s.draft_tokens;
    out[3] = s.accepted;
    out[4] = s.committed;
}

static void validate_dsv41_sampled_params(const vf::sampling::Params& sample) {
    if (!std::isfinite(sample.temperature) || !(sample.temperature > 0.0f)) {
        throw std::invalid_argument("DeepSeek sampled copy step requires finite positive temperature");
    }
    if ((sample.flags & vf::sampling::flag_mask) != 0) {
        throw std::invalid_argument("DeepSeek sampled copy step does not support grammar masks");
    }
    if ((sample.flags & vf::sampling::flag_seen) != 0 ||
        !std::isfinite(sample.presence_penalty) || sample.presence_penalty != 0.0f) {
        throw std::invalid_argument("DeepSeek copy step does not support presence_penalty");
    }
}

static void deepseek_copy_step_impl(void* session_handle,
                                    uint32_t token,
                                    int32_t max_emit,
                                    uint32_t plan,
                                    const vf::sampling::Params* sample,
                                    bool allow_dspark,
                                    uint32_t* out_emitted,
                                    size_t* out_emitted_count,
                                    size_t* out_verify_rows) {
    if (!session_handle || max_emit <= 0 || !out_emitted || !out_emitted_count || !out_verify_rows) {
        throw std::invalid_argument("invalid DeepSeek copy step arguments");
    }
    auto& state = *static_cast<vf::Session*>(session_handle);
    if (!state.model.deepseek || !state.deepseek) {
        throw std::invalid_argument("DeepSeek copy step needs a DeepSeek session");
    }
    auto& ds = *state.deepseek;
    vf::deepseek_validate(state, {&token, 1}, nullptr, false);

    vf::precision::Scope scope(vf::call_context(&state.model, plan, vf::precision::Phase::decode,
                                                nullptr, 1));
    const auto effective_plan = vf::precision::current().effective();
    if (!vf::deepseek_plan_supported(effective_plan)) {
        throw std::invalid_argument("unsupported DeepSeek precision plan");
    }
    if (sample) {
        if (effective_plan != vf::precision::exact) {
            throw std::invalid_argument("DeepSeek sampled copy step requires an exact decode plan");
        }
        validate_dsv41_sampled_params(*sample);
    }

    const bool multimodal = ds.is_multimodal();
    const auto fixed_copy_k = vf::deepseek_copy_draft_k();
    const int copy_ext_max = vf::deepseek_copy_ext_max();
    const bool stock_copy = copy_ext_max == 0;
    const int copy_k = fixed_copy_k.value_or(state.deepseek_copy_window.drafts());
    const int cap_left = ds.context_limit - ds.cursor;
    const int ring_slack = static_cast<int>(ds.swa_rings[0].ring_size()) - ds.config.window_size;
    const int single_draft_cap = multimodal ? 0
        : std::min({vf::dsv41::MAX_SINGLE_VERIFY_ROWS - 1, max_emit - 1, cap_left - 1, ring_slack - 1});
    const int draft_limit = std::min(copy_k, single_draft_cap);

    const bool dspark_ready = allow_dspark && !multimodal && ds.config.has_dspark() &&
                              vf::deepseek_dspark_enabled() && ds.dspark_warm() && !ds.active_step;
    const int dspark_limit = dspark_ready
        ? std::min({vf::deepseek_dspark_fixed_k().value_or(state.deepseek_dspark_budget.limit()),
                    ds.config.dspark_block_size, single_draft_cap})
        : 0;
    std::array<uint32_t, vf::dsv41::MAX_SINGLE_VERIFY_ROWS> u32_tokens{};
    u32_tokens[0] = token;
    const auto drafts = std::span{u32_tokens}.subspan(1);
    const auto stops = [&](uint32_t t) { return state.stops(t); };
    int draft_count = 0;
    if (draft_limit > 0 && state.deepseek_copy && !ds.active_step) {
        if (const auto prefix = state.deepseek_copy_window.unanchored_prefix(dspark_limit)) {
            const int limit = vf::dsv41::CopyDraftWindow::unanchored_limit(
                *prefix, draft_limit, single_draft_cap, fixed_copy_k.has_value() || stock_copy);
            draft_count = state.deepseek_copy->propose_unanchored(
                token, limit, drafts, stops, *prefix,
                stock_copy ? 1 : vf::flash_mtp::CopyHistory::chain_depth);
        }
    }

    int dspark_count = 0;
    std::vector<vf::Array> dspark_q_probs;
    std::vector<float> dspark_confidence;
    const vf::dsv41::DsparkCopyExtConfig copy_ext_cfg{
        .single_draft_cap = single_draft_cap,
        .draft_limit = draft_limit,
        .dspark_limit = dspark_limit,
        .fixed_copy_k = fixed_copy_k.has_value(),
        .ext_max = sample ? 0 : copy_ext_max,
    };
    if (draft_count == 0 && dspark_limit > 0) {
        auto proposal = vf::dsv41::forward_dspark_propose(
            *state.model.deepseek, ds, token, dspark_limit,
            vf::deepseek_dspark_conf_threshold(), dspark_limit > 1, false, false, sample);
        if (sample) {
            dspark_q_probs.reserve(proposal.draft_q_probs.size());
        }
        for (size_t idx = 0; idx < proposal.draft_tokens.size(); ++idx) {
            const uint32_t dt = proposal.draft_tokens[idx];
            if (dspark_count == dspark_limit || (!sample && stops(dt))) {
                break;
            }
            drafts[static_cast<size_t>(dspark_count++)] = dt;
            if (sample && idx < proposal.draft_q_probs.size()) {
                dspark_q_probs.push_back(std::move(proposal.draft_q_probs[idx]));
            }
            if (sample && stops(dt)) {
                break;
            }
        }
        const auto splice = (!sample && state.deepseek_copy)
            ? vf::dsv41::splice_and_extend(*state.deepseek_copy, token, drafts, dspark_count,
                                           proposal.draft_tokens.size(), copy_ext_cfg, stops)
            : vf::dsv41::DsparkCopySplice{dspark_count, 0};
        dspark_count = splice.kept;
        const int extension = splice.copied;
        dspark_confidence = std::move(proposal.confidence_probs);
        // An explicit draft budget or a copy extension keeps the whole neural block.
        if (extension == 0 && !vf::deepseek_dspark_fixed_k()) {
            dspark_count = state.deepseek_dspark_budget.verify_drafts(dspark_confidence, dspark_count);
        }
        if (sample && dspark_q_probs.size() > static_cast<size_t>(dspark_count)) {
            dspark_q_probs.erase(
                dspark_q_probs.begin() + static_cast<std::ptrdiff_t>(dspark_count),
                dspark_q_probs.end());
        }
        draft_count = dspark_count + extension;
    }

    if (state.deepseek_copy && !multimodal) state.deepseek_copy->prepare_append();
    if (draft_count == 0) {
        *out_verify_rows = 1;
        std::vector<vf::dsv41::Session*> sessions{&ds};
        std::vector<int32_t> ids{static_cast<int32_t>(token)};
        const auto lane = vf::deepseek_lane(ds, ids);
        const auto engram = vf::deepseek_engram(state.model, {&lane, 1});
        auto image_mask = vf::deepseek_image_mask(state.model, ids);
        vf::Array scores(0.0f);
        const bool maintain_dspark = !multimodal && vf::deepseek_dspark_maintain(*state.model.deepseek);
        vf::dsv41::forward_decode_batch(*state.model.deepseek, sessions, ids,
                                        image_mask.empty() ? nullptr : &image_mask, &engram,
                                        effective_plan, scores, maintain_dspark);
        uint32_t next = 0;
        if (sample) {
            next = vf::dsv41::profile_decode_readout(ds, [&] {
                auto ro = vf::sampling::sample_readout(scores, {sample, 1}, {});
                vf::mx::eval(ro);
                const uint32_t* w = ro.data<uint32_t>();
                if (!w[0]) {
                    throw std::runtime_error("non-finite text logits");
                }
                return w[1];
            });
        } else {
            next = vf::dsv41::profile_decode_readout(ds, [&] { return vf::read_scores(scores, {}); });
        }
        state.copy_streak_active = false;
        if (state.deepseek_copy && !multimodal) {
            state.deepseek_copy->append({&token, 1});
        }
        out_emitted[0] = next;
        *out_emitted_count = 1;
        state.deepseek_copy_window.settle(0, 0);
        ++state.deepseek_copy_stats.steps;
        ++state.deepseek_copy_stats.committed;
        return;
    }

    const size_t count = static_cast<size_t>(1 + draft_count);
    std::vector<int32_t> ids(u32_tokens.begin(), u32_tokens.begin() + count);
    vf::deepseek_validate(state, {u32_tokens.data(), count}, nullptr, false);
    auto image_mask = vf::deepseek_image_mask(state.model, ids);
    const auto lane = vf::deepseek_lane(ds, ids);
    const auto engram = vf::deepseek_engram(state.model, {&lane, 1});
    const bool maintain_dspark = vf::deepseek_dspark_maintain(*state.model.deepseek);
    *out_verify_rows = count;
    vf::dsv41::VerifyStepResult result;
    try {
        result = vf::dsv41::forward_verify_step(
            *state.model.deepseek, ds, ids, image_mask.empty() ? nullptr : &image_mask,
            &engram, effective_plan, max_emit, state.stop_ids, nullptr, maintain_dspark,
            sample, sample ? std::span<const vf::Array>{dspark_q_probs} : std::span<const vf::Array>{});
    } catch (const vf::NonFiniteTextLogits&) {
        *out_emitted_count = 0;
        return;
    }
    state.copy_streak_active = false;
    if (state.deepseek_copy && result.kept_inputs > 0) {
        state.deepseek_copy->append(
            {u32_tokens.data(), static_cast<size_t>(result.kept_inputs)});
    }
    for (size_t i = 0; i < result.emitted.size(); ++i) {
        out_emitted[i] = result.emitted[i];
    }
    *out_emitted_count = result.emitted.size();
    if (dspark_count > 0) {
        vf::dsv41::settle_dspark_copy_window(
            state.deepseek_copy_window, draft_count, dspark_count,
            result.accepted_drafts, copy_ext_cfg);
        state.deepseek_dspark_budget.observe(dspark_confidence, dspark_count, result.accepted_drafts);
        ++state.deepseek_dspark_stats.steps;
        state.deepseek_dspark_stats.draft_tokens += static_cast<uint64_t>(dspark_count);
        state.deepseek_dspark_stats.accepted += static_cast<uint64_t>(std::min(dspark_count, result.accepted_drafts));
        state.deepseek_dspark_stats.committed += static_cast<uint64_t>(result.emitted.size());
    } else {
        state.deepseek_copy_window.settle(draft_count, result.accepted_drafts, dspark_limit > 0, !stock_copy);
        ++state.deepseek_copy_stats.steps;
        ++state.deepseek_copy_stats.draft_steps;
        state.deepseek_copy_stats.draft_tokens += static_cast<uint64_t>(draft_count);
        state.deepseek_copy_stats.accepted += static_cast<uint64_t>(result.accepted_drafts);
        state.deepseek_copy_stats.committed += static_cast<uint64_t>(result.emitted.size());
        if (dspark_limit > 0) {
            ++state.deepseek_dspark_stats.copy_short_circuits;
        }
    }
}

extern "C" int vf_dsv41_copy_step(void* session_handle,
                                  uint32_t token,
                                  int32_t max_emit,
                                  uint32_t plan,
                                  uint32_t* out_emitted,
                                  size_t* out_emitted_count,
                                  size_t* out_verify_rows,
                                  char* error,
                                  size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        const auto* sampled = vf::sampled_readout;
        deepseek_copy_step_impl(session_handle, token, max_emit, plan,
                                sampled ? &sampled->params : nullptr,
                                sampled == nullptr,
                                out_emitted, out_emitted_count, out_verify_rows);
    });
}

extern "C" int vf_dsv41_copy_step_sampled(void* session_handle,
                                          uint32_t token,
                                          int32_t max_emit,
                                          uint32_t plan,
                                          const vf::sampling::Params* sample,
                                          bool allow_dspark,
                                          uint32_t* out_emitted,
                                          size_t* out_emitted_count,
                                          size_t* out_verify_rows,
                                          char* error,
                                          size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!sample) {
            throw std::invalid_argument("DeepSeek sampled copy step requires sampling params");
        }
        deepseek_copy_step_impl(session_handle, token, max_emit, plan,
                                sample, allow_dspark,
                                out_emitted, out_emitted_count, out_verify_rows);
    });
}

static bool deepseek_copy_batch_borrows_rows(size_t count, vf::precision::Plan plan,
                                             bool trellis, bool dspark) {
    return count <= vf::dsv41::MAX_PREFILL_LANES && plan == vf::precision::exact && (trellis || dspark);
}

extern "C" int vf_dsv41_copy_batch_max_rows(const void* handle, size_t count, uint32_t plan) noexcept {
    const auto& model = *static_cast<const vf::Model*>(handle);
    const bool trellis = model.deepseek->weights.has_trellis_weights();
    const bool dspark = model.deepseek->config.has_dspark() && vf::deepseek_dspark_enabled() &&
                        vf::deepseek_dspark_batch_k(count, trellis) > 0;
    if (deepseek_copy_batch_borrows_rows(count, vf::precision::for_phase(plan, vf::precision::Phase::decode),
                                         trellis, dspark)) {
        return vf::dsv41::MAX_VERIFY_ROWS_PER_LANE;
    }
    return count == 3 || count == 4 ? 5 : vf::dsv41::MAX_WIDE_VERIFY_ROWS_PER_LANE;
}

extern "C" int vf_dsv41_copy_batch_step(const vf::CopyBatchLane* lanes, size_t count,
                                        uint32_t plan, vf::dsv41::CopyBatchStep* out,
                                        char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        using vf::dsv41::MAX_DECODE_LANES;
        using vf::dsv41::MAX_COHORT_VERIFY_ROWS;
        using vf::dsv41::MAX_VERIFY_ROWS_PER_LANE;
        if (!lanes || !out || count < 2 || count > MAX_DECODE_LANES || !lanes[0].session) {
            throw std::invalid_argument("invalid DeepSeek copy batch arguments");
        }
        const auto& model = lanes[0].session->model;
        vf::precision::Scope scope(vf::call_context(&model, plan, vf::precision::Phase::decode, nullptr, count));
        const auto effective_plan = vf::precision::current().effective();
        if (!model.deepseek || !vf::deepseek_plan_supported(effective_plan)) {
            throw std::invalid_argument("DeepSeek copy batches need a supported DeepSeek decode plan");
        }

        std::array<std::array<uint32_t, MAX_VERIFY_ROWS_PER_LANE>, MAX_DECODE_LANES> inputs{};
        bool any_multimodal = false;
        for (size_t i = 0; i < count; ++i) {
            const auto& lane = lanes[i];
            if (!lane.session || &lane.session->model != &model || !lane.session->deepseek ||
                lane.session->deepseek->active_step || lane.max_emit <= 0 ||
                std::any_of(lanes, lanes + i, [&](const auto& earlier) {
                    return earlier.session == lane.session;
                })) {
                throw std::invalid_argument("invalid DeepSeek copy batch lane");
            }
            inputs[i][0] = lane.token;
            any_multimodal |= lane.session->deepseek->is_multimodal();
        }

        // Set VESPERFORGE_DSV41_COPY_BATCH=0 to compare with plain batched decode.
        const char* batch_env = std::getenv("VESPERFORGE_DSV41_COPY_BATCH");
        const bool enabled = !batch_env || std::strcmp(batch_env, "0") != 0;
        const bool trellis = model.deepseek->weights.has_trellis_weights();
        const int dspark_batch_k = vf::deepseek_dspark_batch_k(count, trellis);
        const bool adaptive_dspark_k = std::getenv("VESPERFORGE_DSV41_DSPARK_BATCH_K") == nullptr;
        const bool dspark_enabled = enabled && model.deepseek->config.has_dspark() &&
                                    vf::deepseek_dspark_enabled() && dspark_batch_k > 0;
        const bool wide = count > vf::dsv41::MAX_PREFILL_LANES;
        const bool borrow_rows = deepseek_copy_batch_borrows_rows(count, effective_plan, trellis, dspark_enabled);
        const int lane_row_cap = borrow_rows ? MAX_VERIFY_ROWS_PER_LANE : vf::dsv41::MAX_WIDE_VERIFY_ROWS_PER_LANE;
        const int dspark_per_lane_row_cap = wide ? lane_row_cap
            : std::min(lane_row_cap, vf::dsv41::COPY_BATCH_ROWS / static_cast<int>(count));
        const auto copy_budget = vf::dsv41::copy_batch_budget(static_cast<int>(count),
                                                            wide || dspark_enabled);
        const int row_budget = wide ? MAX_COHORT_VERIFY_ROWS
            : (borrow_rows || dspark_enabled ? vf::dsv41::COPY_BATCH_ROWS : copy_budget.rows);

        std::array<int, MAX_DECODE_LANES> proposed{};
        std::array<int, MAX_DECODE_LANES> dspark_limits{};
        std::array<int, MAX_DECODE_LANES> neural_drafts{};
        std::array<vf::dsv41::DsparkCopyExtConfig, MAX_DECODE_LANES> extension_configs{};
        std::array<std::vector<float>, MAX_DECODE_LANES> confidence{};
        const int extra_budget = row_budget - static_cast<int>(count);
        const int copy_limit_per_lane = copy_budget.lane_drafts;
        const int distribution_rounds = borrow_rows ? lane_row_cap - 1
            : dspark_enabled ? dspark_per_lane_row_cap - 1 : copy_limit_per_lane;
        static thread_local std::array<size_t, MAX_DECODE_LANES + 1> cursors{};
        const size_t first = cursors[count];
        if (enabled) {
            // VESPERFORGE_DSV41_COPY_BATCH_NGRAM sets the verified prefix length from 3 to 16.
            // The default checks six tokens in the existing history ring.
            constexpr size_t confirmed_prefix = 12;
            size_t min_prefix = 6;
            bool force_weak_prefix = false;
            if (const char* env = std::getenv("VESPERFORGE_DSV41_COPY_BATCH_NGRAM"); env && *env) {
                char* end = nullptr;
                const long value = std::strtol(env, &end, 10);
                if (*end == '\0' && value >= 3 && value <= 16) {
                    min_prefix = static_cast<size_t>(value);
                    force_weak_prefix = min_prefix < confirmed_prefix;
                }
            }
            const auto fixed_copy_k = vf::deepseek_copy_draft_k();
            const int copy_k = fixed_copy_k.value_or(3);
            const int extension_max = borrow_rows ? vf::deepseek_copy_ext_max() : 0;
            std::vector<size_t> propose_indices;
            std::vector<vf::dsv41::DsparkProposeLane> propose_lanes;
            if (dspark_enabled) {
                propose_indices.reserve(count);
                propose_lanes.reserve(count);
            }
            for (size_t i = 0; i < count; ++i) {
                const auto& lane = lanes[i];
                const auto& state = *lane.session;
                const auto& ds = *state.deepseek;
                const bool multimodal = ds.is_multimodal();
                const int ring_slack = ds.swa_rings[0].ring_size() - ds.config.window_size;
                const int cap_left = ds.context_limit - ds.cursor;
                const bool lane_dspark_available = dspark_enabled && !multimodal && ds.dspark_warm();

                int lane_draft_cap = multimodal ? 0 : std::max(0, std::min({
                    lane_row_cap - 1, lane.max_emit - 1, cap_left - 1, ring_slack - 1, extra_budget,
                }));
                if (borrow_rows) {
                    // Only the anchor may grow a KV slab. Later ticks can borrow rows
                    // once plain decode has entered the next slab.
                    for (const auto& pool : ds.global_pools) {
                        const int ratio = pool.ratio();
                        const int plain_rows = (ds.cursor + 1) / ratio;
                        const int capacity = plain_rows > pool.capacity_rows()
                            ? pool.next_capacity(plain_rows) : pool.capacity_rows();
                        const int64_t last_end = (static_cast<int64_t>(capacity) + 1) * ratio - 1;
                        lane_draft_cap = static_cast<int>(std::clamp<int64_t>(
                            last_end - ds.cursor - 1, 0, lane_draft_cap));
                    }
                    extension_configs[i] = {
                        .single_draft_cap = lane_draft_cap,
                        .draft_limit = std::min(lane_draft_cap, fixed_copy_k.value_or(state.deepseek_copy_window.drafts())),
                        .dspark_limit = std::min({dspark_batch_k, ds.config.dspark_block_size, lane_draft_cap}),
                        .fixed_copy_k = fixed_copy_k.has_value(),
                        .ext_max = extension_max,
                    };
                }
                const int copy_limit = multimodal ? 0 : borrow_rows
                    ? (fixed_copy_k || state.copy_streak_active ? extension_configs[i].draft_limit
                                                               : std::min(extension_configs[i].draft_limit, 1))
                    : dspark_enabled
                        ? std::min({copy_k, dspark_per_lane_row_cap - 1, lane.max_emit - 1,
                                    cap_left - 1, ring_slack - 1, 4})
                        : std::min({extra_budget, lane.max_emit - 1, cap_left - 1, ring_slack - 1,
                                    state.copy_streak_active ? copy_limit_per_lane : 1});
                if (lane_dspark_available) {
                    dspark_limits[i] = borrow_rows
                        ? std::min(extension_configs[i].dspark_limit, state.deepseek_dspark_budget.limit())
                        : std::min({dspark_batch_k, ds.config.dspark_block_size,
                                    dspark_per_lane_row_cap - 1, lane.max_emit - 1,
                                    cap_left - 1, ring_slack - 1, 5});
                }
                const bool gate_copy = borrow_rows && dspark_limits[i] > 0 && !force_weak_prefix;
                const auto prefix = gate_copy
                    ? state.deepseek_copy_window.unanchored_prefix(dspark_limits[i])
                    : std::optional<size_t>{0};
                const auto stops = [&](uint32_t token) { return state.stops(token); };
                const auto required_prefix = state.copy_streak_active ? min_prefix
                    : std::max(min_prefix, prefix.value_or(0));
                const auto strong_prefix = std::max(required_prefix, confirmed_prefix);
                const bool try_strong = prefix && borrow_rows && copy_limit > 0 && lane_draft_cap > copy_limit &&
                    !fixed_copy_k && (gate_copy || extension_max > 0);
                if (try_strong && state.deepseek_copy) {
                    const int confirmed_limit = vf::dsv41::CopyDraftWindow::unanchored_limit(
                        strong_prefix, extension_configs[i].draft_limit, lane_draft_cap, false);
                    proposed[i] = state.deepseek_copy->propose_unanchored(
                        lane.token, confirmed_limit, std::span{inputs[i]}.subspan(1), stops, strong_prefix);
                }
                if (prefix && proposed[i] == 0 && copy_limit > 0 && state.deepseek_copy &&
                    (!try_strong || required_prefix < strong_prefix)) {
                    proposed[i] = state.deepseek_copy->propose_unanchored(
                        lane.token, copy_limit, std::span{inputs[i]}.subspan(1, static_cast<size_t>(copy_limit)),
                        stops, required_prefix);
                    if (!borrow_rows && !dspark_enabled) {
                        // A rejected suffix must not grow a KV slab ahead of plain decode.
                        for (const auto& pool : ds.global_pools) {
                            if (proposed[i] == 0) break;
                            const int ratio = pool.ratio();
                            const int plain_rows = (ds.cursor + 1) / ratio;
                            const int capacity = plain_rows > pool.capacity_rows()
                                ? pool.next_capacity(plain_rows) : pool.capacity_rows();
                            const int64_t last_end = (static_cast<int64_t>(capacity) + 1) * ratio - 1;
                            proposed[i] = static_cast<int>(std::clamp<int64_t>(
                                last_end - ds.cursor - 1, 0, proposed[i]));
                        }
                    }
                }
                if (proposed[i] == 0 && dspark_limits[i] > 0) {
                    propose_indices.push_back(i);
                    propose_lanes.push_back({&ds, lane.token, dspark_limits[i]});
                }
            }
            if (borrow_rows && !propose_lanes.empty()) {
                auto caps = proposed;
                for (size_t p = 0; p < propose_lanes.size(); ++p) {
                    caps[propose_indices[p]] = propose_lanes[p].max_drafts;
                }
                std::array<int, MAX_DECODE_LANES> grants{};
                vf::dsv41::distribute_copy_batch_drafts(
                    {caps.data(), count}, {grants.data(), count}, extra_budget, first, distribution_rounds);
                for (size_t p = 0; p < propose_lanes.size(); ++p) {
                    propose_lanes[p].max_drafts = grants[propose_indices[p]];
                }
            } else if (wide && !propose_lanes.empty()) {
                // Bound the drafter's own trunk to the rows left after copy proposals.
                int remaining = extra_budget - std::accumulate(proposed.begin(), proposed.begin() + count, 0);
                std::array<int, MAX_DECODE_LANES> draft_caps{};
                for (size_t p = 0; p < propose_lanes.size(); ++p) {
                    draft_caps[propose_indices[p]] = propose_lanes[p].max_drafts;
                    propose_lanes[p].max_drafts = 0;
                }
                const auto pivot = std::lower_bound(propose_indices.begin(), propose_indices.end(), first);
                const size_t lead = static_cast<size_t>(pivot - propose_indices.begin());
                for (int round = 0; round < distribution_rounds && remaining > 0; ++round) {
                    for (size_t j = 0; j < propose_lanes.size() && remaining > 0; ++j) {
                        const size_t p = (lead + j) % propose_lanes.size();
                        if (draft_caps[propose_indices[p]] > round) {
                            ++propose_lanes[p].max_drafts;
                            --remaining;
                        }
                    }
                }
            }
            if (!propose_lanes.empty()) {
                auto proposals = vf::dsv41::forward_dspark_propose_batch(
                    *model.deepseek, propose_lanes, vf::deepseek_dspark_conf_threshold(), true, false,
                    adaptive_dspark_k);
                for (size_t p = 0; p < propose_indices.size(); ++p) {
                    const size_t i = propose_indices[p];
                    const auto& state = *lanes[i].session;
                    const int limit = propose_lanes[p].max_drafts;
                    int draft_count = 0;
                    for (uint32_t dt : proposals[p].draft_tokens) {
                        if (draft_count >= limit || state.stops(dt)) {
                            break;
                        }
                        inputs[i][static_cast<size_t>(++draft_count)] = dt;
                    }
                    if (draft_count > 0) {
                        const auto& cfg = extension_configs[i];
                        auto splice = vf::dsv41::DsparkCopySplice{draft_count, 0};
                        if (borrow_rows && state.deepseek_copy) {
                            splice = vf::dsv41::splice_and_extend(
                                *state.deepseek_copy, lanes[i].token, std::span{inputs[i]}.subspan(1),
                                draft_count, proposals[p].draft_tokens.size(), cfg,
                                [&](uint32_t token) { return state.stops(token); });
                        }
                        confidence[i] = std::move(proposals[p].confidence_probs);
                        if (splice.copied == 0 && adaptive_dspark_k) {
                            splice.kept = state.deepseek_dspark_budget.verify_drafts(confidence[i], splice.kept);
                        }
                        neural_drafts[i] = splice.kept;
                        proposed[i] = splice.kept + splice.copied;
                    }
                }
            }
        }
        std::array<int, MAX_DECODE_LANES> kept_drafts{};
        if (dspark_enabled && !wide && !borrow_rows) {
            for (size_t i = 0; i < count; ++i) {
                kept_drafts[i] = proposed[i];
            }
        } else {
            vf::dsv41::distribute_copy_batch_drafts(
                {proposed.data(), count}, {kept_drafts.data(), count}, extra_budget, first, distribution_rounds);
        }

        std::array<std::array<int32_t, MAX_VERIFY_ROWS_PER_LANE>, MAX_DECODE_LANES> ids{};
        std::array<std::vector<uint8_t>, MAX_DECODE_LANES> masks;
        std::array<vf::DeepSeekEngramLane, MAX_DECODE_LANES> engram_lanes{};
        std::array<vf::dsv41::VerifyCohortLane, MAX_DECODE_LANES> verify_lanes{};
        for (size_t i = 0; i < count; ++i) {
            const auto& lane = lanes[i];
            auto& state = *lane.session;
            const size_t rows = static_cast<size_t>(1 + kept_drafts[i]);
            vf::deepseek_validate(state, {inputs[i].data(), rows}, nullptr, false);
            std::copy_n(inputs[i].data(), rows, ids[i].data());
            const std::span<const int32_t> tokens{ids[i].data(), rows};
            masks[i] = vf::deepseek_image_mask(model, tokens);
            engram_lanes[i] = vf::deepseek_lane(*state.deepseek, tokens);
            verify_lanes[i] = {&*state.deepseek, tokens, masks[i], lane.max_emit, state.stop_ids};
            if (state.deepseek_copy && !state.deepseek->is_multimodal()) state.deepseek_copy->prepare_append();
        }

        // A miss still injects the retained token into the DSpark rings. Keep that
        // update and the target row in the same transaction as speculative rows.
        const auto engram = vf::deepseek_engram(model, {engram_lanes.data(), count});
        const bool maintain_dspark = !any_multimodal && vf::deepseek_dspark_maintain(*model.deepseek);
        const auto steps = vf::dsv41::forward_verify_cohort(
            *model.deepseek, {verify_lanes.data(), count}, &engram, effective_plan, nullptr, maintain_dspark);
        std::copy_n(steps.begin(), count, out);
        if (std::any_of(steps.begin(), steps.begin() + count, [](const auto& step) { return step.nonfinite; })) {
            return;
        }
        const bool has_drafts = std::any_of(kept_drafts.begin(), kept_drafts.begin() + count,
                                            [](int rows) { return rows > 0; });
        if (has_drafts && (wide || borrow_rows || !dspark_enabled)) {
            cursors[count] = (first + 1) % count;
        }
        for (size_t i = 0; i < count; ++i) {
            auto& state = *lanes[i].session;
            const auto& step = steps[i];
            if (state.deepseek_copy && !state.deepseek->is_multimodal()) state.deepseek_copy->append({inputs[i].data(), step.count});
            const int neural = std::min(neural_drafts[i], kept_drafts[i]);
            const int retained_drafts = static_cast<int>(step.count) - 1;
            if (!borrow_rows) {
                state.deepseek_copy_window = {};
                state.deepseek_dspark_budget = {};
            } else if (neural > 0) {
                vf::dsv41::settle_dspark_copy_window(
                    state.deepseek_copy_window, kept_drafts[i], neural, retained_drafts, extension_configs[i]);
                state.deepseek_dspark_budget.observe(confidence[i], neural, retained_drafts);
            } else {
                state.deepseek_copy_window.settle(
                    kept_drafts[i], retained_drafts, kept_drafts[i] > 0 && dspark_limits[i] > 0);
            }
            const bool used_copy = kept_drafts[i] > neural;
            state.copy_streak_active = used_copy && step.count == step.drafted + 1;
            if (neural > 0) {
                ++state.deepseek_dspark_stats.steps;
                state.deepseek_dspark_stats.draft_tokens += neural;
                state.deepseek_dspark_stats.accepted += std::min<int>(neural, step.accepted);
                state.deepseek_dspark_stats.committed += step.count;
            } else if (has_drafts || (enabled && state.deepseek_copy)) {
                auto& stats = state.deepseek_copy_stats;
                ++stats.steps;
                stats.draft_steps += step.drafted > 0;
                stats.draft_tokens += step.drafted;
                stats.accepted += step.accepted;
                stats.committed += step.count;
                if (step.drafted > 0 && dspark_limits[i] > 0) {
                    ++state.deepseek_dspark_stats.copy_short_circuits;
                }
            }
        }
    });
}

extern "C" int vf_dsv41_copy_batch_sampled_step(const vf::SampledCopyBatchLane* lanes,
                                                size_t count,
                                                uint32_t plan,
                                                bool allow_dspark,
                                                vf::dsv41::CopyBatchStep* out,
                                                char* error,
                                                size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        using vf::dsv41::MAX_PREFILL_LANES;
        using vf::dsv41::MAX_VERIFY_ROWS_PER_LANE;
        if (!lanes || !out || count < 2 || count > MAX_PREFILL_LANES || !lanes[0].session) {
            throw std::invalid_argument("invalid DeepSeek sampled copy batch arguments");
        }
        const auto& model = lanes[0].session->model;
        vf::precision::Scope scope(vf::call_context(&model, plan, vf::precision::Phase::decode, nullptr, count));
        const auto effective_plan = vf::precision::current().effective();
        if (!model.deepseek || effective_plan != vf::precision::exact) {
            throw std::invalid_argument("DeepSeek sampled copy batches need an exact DeepSeek decode plan");
        }

        std::array<std::array<uint32_t, MAX_VERIFY_ROWS_PER_LANE>, MAX_PREFILL_LANES> inputs{};
        bool any_multimodal = false;
        for (size_t i = 0; i < count; ++i) {
            const auto& lane = lanes[i];
            if (!lane.session || &lane.session->model != &model || !lane.session->deepseek ||
                lane.session->deepseek->active_step || lane.max_emit <= 0 ||
                std::any_of(lanes, lanes + i, [&](const auto& earlier) {
                    return earlier.session == lane.session;
                })) {
                throw std::invalid_argument("invalid DeepSeek sampled copy batch lane");
            }
            validate_dsv41_sampled_params(lane.sample);
            inputs[i][0] = lane.token;
            any_multimodal |= lane.session->deepseek->is_multimodal();
        }

        const char* batch_env = std::getenv("VESPERFORGE_DSV41_COPY_BATCH");
        const bool enabled = !batch_env || std::strcmp(batch_env, "0") != 0;
        const bool trellis = model.deepseek->weights.has_trellis_weights();
        const int dspark_batch_k = vf::deepseek_dspark_batch_k(count, trellis);
        const bool adaptive_dspark_k = std::getenv("VESPERFORGE_DSV41_DSPARK_BATCH_K") == nullptr;
        const bool dspark_enabled = allow_dspark && enabled && model.deepseek->config.has_dspark() &&
                                    vf::deepseek_dspark_enabled() && dspark_batch_k > 0;
        const bool borrow_rows = deepseek_copy_batch_borrows_rows(count, effective_plan, trellis, dspark_enabled);
        const int lane_row_cap = borrow_rows ? MAX_VERIFY_ROWS_PER_LANE : vf::dsv41::MAX_WIDE_VERIFY_ROWS_PER_LANE;
        const int dspark_per_lane_row_cap = std::min(lane_row_cap, vf::dsv41::COPY_BATCH_ROWS / static_cast<int>(count));
        const auto copy_budget = vf::dsv41::copy_batch_budget(static_cast<int>(count), dspark_enabled);
        const int row_budget = (borrow_rows || dspark_enabled) ? vf::dsv41::COPY_BATCH_ROWS : copy_budget.rows;

        std::array<int, MAX_PREFILL_LANES> proposed{};
        std::array<int, MAX_PREFILL_LANES> dspark_limits{};
        std::array<int, MAX_PREFILL_LANES> neural_drafts{};
        std::array<vf::dsv41::DsparkCopyExtConfig, MAX_PREFILL_LANES> extension_configs{};
        std::array<std::vector<float>, MAX_PREFILL_LANES> confidence{};
        std::array<std::vector<vf::Array>, MAX_PREFILL_LANES> lane_q_probs{};
        const int extra_budget = row_budget - static_cast<int>(count);
        const int copy_limit_per_lane = copy_budget.lane_drafts;
        const int distribution_rounds = borrow_rows ? lane_row_cap - 1
            : dspark_enabled ? dspark_per_lane_row_cap - 1 : copy_limit_per_lane;
        static thread_local std::array<size_t, MAX_PREFILL_LANES + 1> cursors{};
        const size_t first = cursors[count];
        if (enabled) {
            constexpr size_t confirmed_prefix = 12;
            size_t min_prefix = 6;
            bool force_weak_prefix = false;
            if (const char* env = std::getenv("VESPERFORGE_DSV41_COPY_BATCH_NGRAM"); env && *env) {
                char* end = nullptr;
                const long value = std::strtol(env, &end, 10);
                if (*end == '\0' && value >= 3 && value <= 16) {
                    min_prefix = static_cast<size_t>(value);
                    force_weak_prefix = min_prefix < confirmed_prefix;
                }
            }
            const auto fixed_copy_k = vf::deepseek_copy_draft_k();
            const int copy_k = fixed_copy_k.value_or(3);
            std::vector<size_t> propose_indices;
            std::vector<vf::dsv41::DsparkProposeLane> propose_lanes;
            if (dspark_enabled) {
                propose_indices.reserve(count);
                propose_lanes.reserve(count);
            }
            for (size_t i = 0; i < count; ++i) {
                const auto& lane = lanes[i];
                const auto& state = *lane.session;
                const auto& ds = *state.deepseek;
                const bool multimodal = ds.is_multimodal();
                const int ring_slack = ds.swa_rings[0].ring_size() - ds.config.window_size;
                const int cap_left = ds.context_limit - ds.cursor;
                const bool lane_dspark_available = dspark_enabled && !multimodal && ds.dspark_warm();

                int lane_draft_cap = multimodal ? 0 : std::max(0, std::min({
                    lane_row_cap - 1, lane.max_emit - 1, cap_left - 1, ring_slack - 1, extra_budget,
                }));
                if (borrow_rows) {
                    for (const auto& pool : ds.global_pools) {
                        const int ratio = pool.ratio();
                        const int plain_rows = (ds.cursor + 1) / ratio;
                        const int capacity_rows = plain_rows > pool.capacity_rows()
                            ? pool.next_capacity(plain_rows) : pool.capacity_rows();
                        const int64_t last_end = (static_cast<int64_t>(capacity_rows) + 1) * ratio - 1;
                        lane_draft_cap = static_cast<int>(std::clamp<int64_t>(
                            last_end - ds.cursor - 1, 0, lane_draft_cap));
                    }
                    extension_configs[i] = {
                        .single_draft_cap = lane_draft_cap,
                        .draft_limit = std::min(lane_draft_cap, fixed_copy_k.value_or(state.deepseek_copy_window.drafts())),
                        .dspark_limit = std::min({dspark_batch_k, ds.config.dspark_block_size, lane_draft_cap}),
                        .fixed_copy_k = fixed_copy_k.has_value(),
                        .ext_max = 0,
                    };
                }
                const int copy_limit = multimodal ? 0 : borrow_rows
                    ? (fixed_copy_k || state.copy_streak_active ? extension_configs[i].draft_limit
                                                               : std::min(extension_configs[i].draft_limit, 1))
                    : dspark_enabled
                        ? std::min({copy_k, dspark_per_lane_row_cap - 1, lane.max_emit - 1,
                                    cap_left - 1, ring_slack - 1, 4})
                        : std::min({extra_budget, lane.max_emit - 1, cap_left - 1, ring_slack - 1,
                                    state.copy_streak_active ? copy_limit_per_lane : 1});
                if (lane_dspark_available) {
                    dspark_limits[i] = borrow_rows
                        ? std::min(extension_configs[i].dspark_limit, state.deepseek_dspark_budget.limit())
                        : std::min({dspark_batch_k, ds.config.dspark_block_size,
                                    dspark_per_lane_row_cap - 1, lane.max_emit - 1,
                                    cap_left - 1, ring_slack - 1, 5});
                }
                const bool gate_copy = borrow_rows && dspark_limits[i] > 0 && !force_weak_prefix;
                const auto prefix = gate_copy
                    ? state.deepseek_copy_window.unanchored_prefix(dspark_limits[i])
                    : std::optional<size_t>{0};
                const auto stops = [&](uint32_t token) { return state.stops(token); };
                const auto required_prefix = state.copy_streak_active ? min_prefix
                    : std::max(min_prefix, prefix.value_or(0));
                const auto strong_prefix = std::max(required_prefix, confirmed_prefix);
                const bool try_strong = prefix && borrow_rows && copy_limit > 0 && lane_draft_cap > copy_limit &&
                    !fixed_copy_k && gate_copy;
                if (try_strong && state.deepseek_copy) {
                    const int confirmed_limit = vf::dsv41::CopyDraftWindow::unanchored_limit(
                        strong_prefix, extension_configs[i].draft_limit, lane_draft_cap, false);
                    proposed[i] = state.deepseek_copy->propose_unanchored(
                        lane.token, confirmed_limit, std::span{inputs[i]}.subspan(1), stops, strong_prefix);
                }
                if (prefix && proposed[i] == 0 && copy_limit > 0 && state.deepseek_copy &&
                    (!try_strong || required_prefix < strong_prefix)) {
                    proposed[i] = state.deepseek_copy->propose_unanchored(
                        lane.token, copy_limit, std::span{inputs[i]}.subspan(1, static_cast<size_t>(copy_limit)),
                        stops, required_prefix);
                    if (!borrow_rows && !dspark_enabled) {
                        for (const auto& pool : ds.global_pools) {
                            if (proposed[i] == 0) break;
                            const int ratio = pool.ratio();
                            const int plain_rows = (ds.cursor + 1) / ratio;
                            const int capacity_rows = plain_rows > pool.capacity_rows()
                                ? pool.next_capacity(plain_rows) : pool.capacity_rows();
                            const int64_t last_end = (static_cast<int64_t>(capacity_rows) + 1) * ratio - 1;
                            proposed[i] = static_cast<int>(std::clamp<int64_t>(
                                last_end - ds.cursor - 1, 0, proposed[i]));
                        }
                    }
                }
                if (proposed[i] == 0 && dspark_limits[i] > 0) {
                    propose_indices.push_back(i);
                    propose_lanes.push_back({&ds, lane.token, dspark_limits[i], &lane.sample});
                }
            }
            if (borrow_rows && !propose_lanes.empty()) {
                auto caps = proposed;
                for (size_t p = 0; p < propose_lanes.size(); ++p) {
                    caps[propose_indices[p]] = propose_lanes[p].max_drafts;
                }
                std::array<int, MAX_PREFILL_LANES> grants{};
                vf::dsv41::distribute_copy_batch_drafts(
                    {caps.data(), count}, {grants.data(), count}, extra_budget, first, distribution_rounds);
                for (size_t p = 0; p < propose_lanes.size(); ++p) {
                    propose_lanes[p].max_drafts = grants[propose_indices[p]];
                }
            }
            if (!propose_lanes.empty()) {
                auto proposals = vf::dsv41::forward_dspark_propose_batch(
                    *model.deepseek, propose_lanes, vf::deepseek_dspark_conf_threshold(), true, false,
                    adaptive_dspark_k);
                for (size_t p = 0; p < propose_indices.size(); ++p) {
                    const size_t i = propose_indices[p];
                    const auto& state = *lanes[i].session;
                    const int limit = propose_lanes[p].max_drafts;
                    int draft_count = 0;
                    lane_q_probs[i].reserve(proposals[p].draft_q_probs.size());
                    for (size_t idx = 0; idx < proposals[p].draft_tokens.size(); ++idx) {
                        const uint32_t dt = proposals[p].draft_tokens[idx];
                        if (draft_count >= limit) {
                            break;
                        }
                        inputs[i][static_cast<size_t>(++draft_count)] = dt;
                        if (idx < proposals[p].draft_q_probs.size()) {
                            lane_q_probs[i].push_back(std::move(proposals[p].draft_q_probs[idx]));
                        }
                        if (state.stops(dt)) {
                            break;
                        }
                    }
                    if (draft_count > 0) {
                        confidence[i] = std::move(proposals[p].confidence_probs);
                        if (adaptive_dspark_k) {
                            draft_count = state.deepseek_dspark_budget.verify_drafts(confidence[i], draft_count);
                        }
                        if (lane_q_probs[i].size() > static_cast<size_t>(draft_count)) {
                            lane_q_probs[i].erase(
                                lane_q_probs[i].begin() + static_cast<std::ptrdiff_t>(draft_count),
                                lane_q_probs[i].end());
                        }
                        neural_drafts[i] = draft_count;
                        proposed[i] = draft_count;
                    }
                }
            }
        }

        std::array<int, MAX_PREFILL_LANES> kept_drafts{};
        if (dspark_enabled && !borrow_rows) {
            for (size_t i = 0; i < count; ++i) {
                kept_drafts[i] = proposed[i];
            }
        } else {
            vf::dsv41::distribute_copy_batch_drafts(
                {proposed.data(), count}, {kept_drafts.data(), count}, extra_budget, first, distribution_rounds);
        }

        std::array<std::array<int32_t, MAX_VERIFY_ROWS_PER_LANE>, MAX_PREFILL_LANES> ids{};
        std::array<std::vector<uint8_t>, MAX_PREFILL_LANES> masks;
        std::array<vf::DeepSeekEngramLane, MAX_PREFILL_LANES> engram_lanes{};
        std::array<vf::dsv41::VerifyCohortLane, MAX_PREFILL_LANES> verify_lanes{};
        for (size_t i = 0; i < count; ++i) {
            const auto& lane = lanes[i];
            auto& state = *lane.session;
            if (neural_drafts[i] > kept_drafts[i]) {
                neural_drafts[i] = kept_drafts[i];
            }
            if (lane_q_probs[i].size() > static_cast<size_t>(kept_drafts[i])) {
                lane_q_probs[i].erase(
                    lane_q_probs[i].begin() + static_cast<std::ptrdiff_t>(kept_drafts[i]),
                    lane_q_probs[i].end());
            }
            const size_t rows = static_cast<size_t>(1 + kept_drafts[i]);
            vf::deepseek_validate(state, {inputs[i].data(), rows}, nullptr, false);
            std::copy_n(inputs[i].data(), rows, ids[i].data());
            const std::span<const int32_t> tokens{ids[i].data(), rows};
            masks[i] = vf::deepseek_image_mask(model, tokens);
            engram_lanes[i] = vf::deepseek_lane(*state.deepseek, tokens);
            verify_lanes[i] = {&*state.deepseek, tokens, masks[i], lane.max_emit, state.stop_ids,
                               &lane.sample, lane_q_probs[i]};
            if (state.deepseek_copy && !state.deepseek->is_multimodal()) state.deepseek_copy->prepare_append();
        }

        const auto engram = vf::deepseek_engram(model, {engram_lanes.data(), count});
        const bool maintain_dspark = !any_multimodal && vf::deepseek_dspark_maintain(*model.deepseek);
        const auto steps = vf::dsv41::forward_verify_cohort(
            *model.deepseek, {verify_lanes.data(), count}, &engram, effective_plan, nullptr, maintain_dspark);
        std::copy_n(steps.begin(), count, out);
        if (std::any_of(steps.begin(), steps.begin() + count, [](const auto& step) { return step.nonfinite; })) {
            return;
        }
        const bool has_drafts = std::any_of(kept_drafts.begin(), kept_drafts.begin() + count,
                                            [](int rows) { return rows > 0; });
        if (has_drafts && (borrow_rows || !dspark_enabled)) {
            cursors[count] = (first + 1) % count;
        }
        for (size_t i = 0; i < count; ++i) {
            auto& state = *lanes[i].session;
            const auto& step = steps[i];
            if (state.deepseek_copy && !state.deepseek->is_multimodal()) {
                state.deepseek_copy->append({inputs[i].data(), step.count});
            }
            const int neural = std::min(neural_drafts[i], kept_drafts[i]);
            const int retained_drafts = static_cast<int>(step.count) - 1;
            if (!borrow_rows) {
                state.deepseek_copy_window = {};
                state.deepseek_dspark_budget = {};
            } else if (neural > 0) {
                vf::dsv41::settle_dspark_copy_window(
                    state.deepseek_copy_window, kept_drafts[i], neural, retained_drafts, extension_configs[i]);
                state.deepseek_dspark_budget.observe(confidence[i], neural, retained_drafts);
            } else {
                state.deepseek_copy_window.settle(
                    kept_drafts[i], retained_drafts, kept_drafts[i] > 0 && dspark_limits[i] > 0);
            }
            const bool used_copy = kept_drafts[i] > neural;
            state.copy_streak_active = used_copy && step.count == step.drafted + 1;
            if (neural > 0) {
                ++state.deepseek_dspark_stats.steps;
                state.deepseek_dspark_stats.draft_tokens += neural;
                state.deepseek_dspark_stats.accepted += std::min<int>(neural, step.accepted);
                state.deepseek_dspark_stats.committed += step.count;
            } else if (has_drafts || (enabled && state.deepseek_copy)) {
                auto& stats = state.deepseek_copy_stats;
                ++stats.steps;
                stats.draft_steps += step.drafted > 0;
                stats.draft_tokens += step.drafted;
                stats.accepted += step.accepted;
                stats.committed += step.count;
                if (step.drafted > 0 && dspark_limits[i] > 0) {
                    ++state.deepseek_dspark_stats.copy_short_circuits;
                }
            }
        }
    });
}

extern "C" void vf_qwen27_prefill_timing(uint64_t* out) noexcept {
    std::copy(vf::qwen27_prefill_phases.begin(), vf::qwen27_prefill_phases.end(), out);
    out[7] = vf::qwen27_prefill_async_submissions;
}

extern "C" void vf_qwen27_batch_modes(uint64_t* out) noexcept {
    out[0] = vf::row_exact_qmv::paired_four_calls;
    out[1] = vf::qwen35::stock_m4_layers;
    out[2] = vf::dense_stock_m4_projection_calls;
}

extern "C" void vf_qwen27_row_exact_counts(uint64_t* out) noexcept {
    // Widths 0..4: the C ABI buffer holds five counts.
    std::copy_n(vf::row_exact_qmv::calls.begin(), 5, out);
}

extern "C" void vf_qwen27_shared_attention_counts(uint64_t* out) noexcept {
    const auto& counts = vf::qwen35::shared_attention_layers;
    std::copy(counts.begin(), counts.end(), out);
}

extern "C" void vf_flash_batch_counts(uint64_t* out) noexcept {
    const auto& counts = vf::flash_batch_counts;
    std::copy(counts.ticks_by_width.begin(), counts.ticks_by_width.end(), out);
    std::copy(counts.shared_layers_by_width.begin(), counts.shared_layers_by_width.end(), out + 5);
    std::copy(counts.fused_moe_layers_by_width.begin(), counts.fused_moe_layers_by_width.end(), out + 10);
}

extern "C" void vf_flash_router_counts(uint64_t* out) noexcept {
    std::copy_n(vf::flash_decode_moe::router_gemv_calls.begin(), 5, out);
    std::copy_n(vf::flash_decode_moe::router_select_calls.begin(), 5, out + 5);
    std::copy_n(vf::flash_decode_moe::router_softmax_calls.begin(), 5, out + 10);
}

extern "C" void vf_flash_batch_qsa_counts(uint64_t* out) noexcept {
    std::copy_n(vf::qsa_indexed_decode::batch_lane_calls.begin(), 5, out);
    std::copy_n(vf::flash_batch_qk_prep::dispatches.begin(), 5, out + 5);
}

extern "C" void vf_flash_batch_shared_projection_counts(uint64_t* out) noexcept {
    const auto& counts = vf::flash_batch_counts;
    std::copy(counts.shared_gdn_by_width.begin(), counts.shared_gdn_by_width.end(), out);
    std::copy(counts.shared_full_by_width.begin(), counts.shared_full_by_width.end(), out + 5);
    std::copy(counts.shared_ple_by_width.begin(), counts.shared_ple_by_width.end(), out + 10);
    std::copy(counts.wide_attention_layers_by_width.begin(),
              counts.wide_attention_layers_by_width.end(), out + 15);
}

extern "C" void vf_flash_batch_row_exact_qmv_counts(uint64_t* out) noexcept {
    std::copy_n(vf::row_exact_qmv::calls.begin(), 5, out);
}

extern "C" void vf_flash_batch_hc_v2_counts(uint64_t* out) noexcept {
    std::copy_n(vf::flash_hc_v2::calls_by_width, 5, out);
    std::copy_n(vf::flash_hc_v2::writes_by_width, 5, out + 5);
}

extern "C" int vf_glm_decode_batch_p(const vf::DecodeLane* lanes, size_t count, uint32_t* next,
                                     float* margins, uint32_t flags, uint32_t async_interval,
                                     uint32_t plan, vf::precision::Health* health,
                                     char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!lanes || !next || count < 2 || count > vf::glm53::max_batch_lanes) {
            throw std::invalid_argument("invalid GLM batch lane buffers");
        }
        vf::precision::Scope scope(vf::call_context(vf::lane_model(lanes, count), plan,
                                                    vf::precision::Phase::decode, health, count));
        vf::decode_glm_lanes({lanes, count}, {next, count}, {margins, margins ? count : 0},
                             flags, async_interval);
    });
}

extern "C" void vf_glm_decode_route_policy(uint64_t* out) noexcept {
    vf::precision::Scope scope(vf::precision::reporting_context());
    out[0] = vf::glm_decode_profile::router_widths();
    out[1] = vf::glm_decode_profile::routed_widths();
    out[2] = vf::glm_decode_profile::hc_mix_widths();
    out[3] = vf::glm_decode_profile::hc_mix_batch_widths();
}

extern "C" void vf_glm_router_counts(uint64_t* out) noexcept {
    for (const auto& width : vf::glm_router::counters) {
        out = std::copy(width.begin(), width.end(), out);
    }
}

extern "C" uint64_t vf_glm_batch_shared_moe_width_mask() noexcept {
    vf::precision::Scope scope(vf::precision::reporting_context());
    return vf::glm_decode_profile::shared_moe_widths();
}

extern "C" void vf_glm_batched_shared_moe_counts(uint64_t* out) noexcept {
    const auto& counts = vf::glm_decode_moe::counts;
    std::copy(counts.shared_layers.begin(), counts.shared_layers.end(), out);
    std::copy(counts.shared_verified.begin(), counts.shared_verified.end(), out + 5);
}

extern "C" void vf_glm_batched_routed_counts(uint64_t* out) noexcept {
    const auto& c = vf::glm_decode_moe::counts;
    std::copy(c.batched_layers.begin(), c.batched_layers.end(), out);
    std::copy(c.batched_verified.begin(), c.batched_verified.end(), out + c.batched_layers.size());
}

extern "C" void vf_glm_batch_counts(uint64_t* out) noexcept {
    const auto& counts = vf::glm53::batch_counts;
    for (const auto& table : {counts.shared, counts.fallback}) {
        for (const auto& family : table) {
            out = std::copy(family.begin(), family.end(), out);
        }
    }
    for (const auto& values : {counts.kda_lanes, counts.mla_lanes, counts.routed_singleton_layers}) {
        out = std::copy(values.begin(), values.end(), out);
    }
}

extern "C" int vf_glm_decode_p(void* handle, uint32_t input, float* logits, size_t vocab,
                               uint32_t* next, uint32_t flags, uint32_t async_interval,
                               uint32_t plan, vf::precision::Health* health,
                               char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& session = *static_cast<vf::Session*>(handle);
        if (!session.model.glm || !next || async_interval == 0) {
            throw std::runtime_error("invalid GLM decode schedule");
        }
        vf::precision::Scope scope(vf::call_context(&session.model, plan, vf::precision::Phase::decode,
                                                    health, 1, &session));
        vf::glm_schedule::Decode schedule(flags, async_interval);
        vf::forward(session, {&input, 1}, nullptr, {}, {logits, logits ? vocab : 0}, vocab,
                    next, true, false, &schedule);
    });
}

extern "C" void vf_glm_kda_prefill_counts(uint64_t* out) noexcept {
    std::copy(vf::glm53::kda_prefill_counts.begin(),vf::glm53::kda_prefill_counts.end(),out);
}

extern "C" void vf_glm_sparse_prefill_counts(uint64_t* out) noexcept {
    const auto& counts = vf::glm53::sparse_prefill_counts;
    out[0] = counts.groups;
    out[1] = counts.tiles;
    out[2] = counts.max_pending;
}

extern "C" void vf_glm_conv_tail_counts(uint64_t* out) noexcept {
    const auto& counts = vf::glm53::conv_tail_counts;
    out[0] = counts.copies;
    out[1] = counts.checked;
    out[2] = counts.copied_bytes;
    out[3] = counts.verified_backing_bytes;
}

extern "C" void vf_glm_moe_counts(uint64_t* out) noexcept {
    out[0] = vf::glm53::moe_counts.sorted_layers;
    out[1] = vf::glm53::moe_counts.sorted_routes;
    out[2] = vf::glm_decode_moe::counts.layers;
    out[3] = vf::glm_decode_moe::counts.verified;
}

extern "C" void vf_glm_hc_mix_dispatches(uint64_t* out) noexcept {
    const auto& dispatches = vf::glm_hc_mix::dispatches_by_width;
    std::copy(dispatches.begin(), dispatches.end(), out);
}

extern "C" uint64_t vf_glm_hc_mix_count() noexcept {
    return vf::glm_hc_mix::calls;
}

extern "C" void vf_flash_hc_bulk_counts(uint64_t* out) noexcept {
    out[0] = vf::flash_hc_bulk::norm_calls;
    out[1] = vf::flash_hc_bulk::write_norm_calls;
}

extern "C" void vf_flash_prefill_gate_up_usage(uint64_t* out) noexcept {
    const auto& usage = vf::flash_prefill_moe::usage;
    out[0] = usage.probe_passed;
    out[1] = usage.calls;
    out[2] = usage.routed_rows;
}

extern "C" uint64_t vf_flash_prefill_layer_eval_count() noexcept {
    return vf::flash_prefill_layer_evals;
}

extern "C" uint64_t vf_flash_gdn_tb12_count() noexcept {
    return vf::gdn::tb12_calls;
}

extern "C" uint64_t vf_flash_gdn_prefill_prework_count() noexcept {
    return vf::gdn::prefill_prework_calls;
}

extern "C" void vf_flash_prefill_pipeline_counts(uint64_t* out) noexcept {
    const auto& counts = vf::flash_prefill_pipeline::counts;
    out[0] = counts.submissions;
    out[1] = counts.fences;
    out[2] = counts.roots;
}

extern "C" void vf_flash_qsa_counts(uint64_t* rows) noexcept {
    const auto& counts = vf::qsa_native::counts;
    rows[0] = counts.dense_rows;
    rows[1] = counts.portable_sparse_rows;
    rows[2] = counts.nax_sparse_rows;
    rows[3] = counts.metal_sparse_rows;
}

extern "C" std::uint64_t vf_flash_kv_reuse_count() noexcept {
    return vf::attention_detail::flash_kv_reuse_calls;
}

extern "C" void vf_flash_singleton_counts(uint64_t* out) noexcept {
    out[0] = vf::qsa_singleton::selected_rows;
    out[1] = vf::qsa_singleton::bank_updates;
    out[2] = vf::qsa_singleton::bank_grows;
    out[3] = vf::hc_cross_writes;
    out[4] = vf::hc_cross_flushes;
}

extern "C" uint64_t vf_flash_qk_prep_count() noexcept {
    return vf::flash_qk_prep::calls;
}

extern "C" uint64_t vf_flash_ple_packed_count() noexcept {
    return vf::ple_detail::packed_decode_calls;
}

extern "C" void vf_flash_hc_v2_counts(uint64_t* out) noexcept {
    out[0] = vf::flash_hc_v2::calls;
    out[1] = vf::flash_hc_v2::write_calls;
}

extern "C" std::uint64_t vf_flash_gdn_decode_count() noexcept {
    return vf::gdn::decode_calls + vf::gdn_multistep::calls;
}

extern "C" std::uint64_t vf_flash_qsa_indexed_decode_count() noexcept {
    return vf::qsa_indexed_decode::calls;
}

extern "C" void vf_flash_decode_moe_counts(uint64_t* out) noexcept {
    const auto& counts = vf::flash_decode_moe::counts;
    out[0] = counts.layers;
    out[1] = counts.alias_layers;
    out[2] = counts.verified_layers;
}

// Load the checkpoint's native MTP head (`language_model.mtp.*`, `mtp.*`, or GLM `layers.45.*`).
extern "C" int vf_text_mtp_request(void* handle, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& model = *static_cast<vf::Model*>(handle);
        model.mtp_requested = true;
    });
}

extern "C" int vf_glm_mtp_set_eos(void* handle, const uint32_t* ids, size_t count,
                                  char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& model = *static_cast<vf::Model*>(handle);
        if (!model.glm || !ids || count == 0) {
            throw std::invalid_argument("GLM NextN requires EOS IDs");
        }
        model.glm_mtp_eos.assign(ids, ids + count);
    });
}

// Flash head geometry from config.json; 0 keeps the trunk value. Call with the request.
extern "C" int vf_flash_geometry_config(
    void* handle, int hidden_size, int hc_lowrank, int q_heads, int kv_heads,
    int linear_k_heads, int linear_v_heads, int experts, int moe_intermediate,
    int shared_intermediate, int ple_head_width, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& model = *static_cast<vf::Model*>(handle);
        if (model.glm || model.dense_27b) {
            throw std::invalid_argument("Flash geometry requires a Flash/Qwen4 MoE model");
        }
        auto geom = model.flash_geom;
        const auto keep = [](int& field, int value) {
            if (value > 0) {
                field = value;
            }
        };
        keep(geom.hidden_size, hidden_size);
        keep(geom.hc_lowrank, hc_lowrank);
        keep(geom.q_heads, q_heads);
        keep(geom.kv_heads, kv_heads);
        keep(geom.linear_k_heads, linear_k_heads);
        keep(geom.linear_v_heads, linear_v_heads);
        keep(geom.experts, experts);
        keep(geom.moe_intermediate, moe_intermediate);
        keep(geom.shared_intermediate, shared_intermediate);
        keep(geom.ple_head_width, ple_head_width);
        geom.top_k = model.top_k;
        // The fused kernels are instantiated for these two geometries only.
        if (!geom.is_80b() && !geom.is_a3b()) {
            throw std::invalid_argument("unsupported Flash geometry (Flash-Next 80B or Qwen4-35B-A3B)");
        }
        model.flash_geom = geom;
        if (model.flash_mtp_experts == vf::experts) {
            model.flash_mtp_experts = geom.experts;
        }
    });
}

extern "C" int vf_flash_mtp_config(void* handle, size_t experts, size_t top_k, char* error,
                                   size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& model = *static_cast<vf::Model*>(handle);
        if (model.glm || model.dense_27b) {
            throw std::invalid_argument("Flash MTP configuration requires a Flash-Next model");
        }
        if (experts > 0) {
            model.flash_mtp_experts = static_cast<int>(experts);
        }
        model.flash_mtp_top_k = static_cast<int>(top_k);
    });
}

extern "C" int vf_bailing_mtp_ready(const void* handle, bool* ready, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!handle || !ready) throw std::invalid_argument("invalid Bailing MTP readiness arguments");
        const auto& state = static_cast<const vf::Session*>(handle)->bailing.value();
        *ready = state.mtp_enabled && !state.is_multimodal() && state.has_last_hidden();
    });
}

namespace vf {

// Verify one Bailing NextN lane: [tok0, draft1] and, when the session's committed inputs
// continue the current 6-gram past draft1, the copy rows after it (4, 6 or 8 rows in all, at
// most `max_rows`). Every row runs the exact verification, so copy rows change only how many
// tokens a step commits.
void verify_bailing_lane(Session& state, uint32_t tok0, uint32_t draft1, int32_t position, int max_rows,
                         MtpStep& step) {
    auto& session = state.bailing.value();
    const auto& model = *state.model.bailing;
    const uint32_t pair[] = {tok0, draft1};
    bailing_validate(state, pair, nullptr, 1);
    if (max_rows < 2 || position != session.position() || !session.mtp_enabled ||
        session.mla_kv(session.config().num_hidden_layers).length() != position) {
        throw std::invalid_argument("Bailing MTP draft is not aligned");
    }
    std::array<uint32_t, flash_mtp::max_verify_rows> ids{tok0, draft1};
    int rows = 2;
    const int first_level = flash_mtp::CopyHistory::levels.front();
    const bool copy = state.bailing_copy_ready() && max_rows >= first_level && !state.stops(draft1);
    if (copy) {
        const auto vocab = static_cast<uint32_t>(model.config.vocab_size);
        const int limit = std::min({state.bailing_copy->level(), max_rows, flash_mtp::max_verify_rows}) - 2;
        const int copied = state.bailing_copy->propose(tok0, draft1, limit, std::span(ids).subspan(2),
                                                       [&](uint32_t token) { return token >= vocab || state.stops(token); });
        // Copy steps keep even row counts.
        const int even = (2 + copied) & ~1;
        rows = even >= first_level ? even : 2;
    }
    std::array<int32_t, flash_mtp::max_verify_rows> tokens{};
    std::copy_n(ids.begin(), rows, tokens.begin());
    const auto result = bailing::forward_mtp_verify(model, session, {tokens.data(), static_cast<size_t>(rows)},
                                                    precision::exact, state.stop_ids);
    state.append_bailing_copy({ids.data(), static_cast<size_t>(result.kept_inputs)});
    if (copy) {
        state.bailing_copy->settle(rows, result.kept_inputs);
    }
    step.count = result.kept_inputs;
    step.draft = UINT32_MAX;
    std::copy(result.emitted.begin(), result.emitted.end(), step.tokens);
    // A step counts one NextN hit when the head's draft is kept, however many copy rows follow.
    ++session.mtp_stats[1];
    session.mtp_stats[2] += result.kept_inputs > 1;
    session.mtp_stats[3] += result.kept_inputs;
}

}  // namespace vf

extern "C" int vf_bailing_mtp_step(void* handle, uint32_t token, uint32_t draft, int32_t position,
                                   uint32_t max_rows, vf::MtpStep* step, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!handle || !step) throw std::invalid_argument("invalid Bailing MTP step arguments");
        auto& state = *static_cast<vf::Session*>(handle);
        const int rows = static_cast<int>(std::min<uint32_t>(max_rows, vf::flash_mtp::max_verify_rows));
        vf::verify_bailing_lane(state, token, draft, position, rows, *step);
    });
}

extern "C" int vf_bailing_mtp_draft_batch(void* const* sessions, const uint32_t* tokens, size_t count,
                                          uint32_t* drafts, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!sessions || !tokens || !drafts || count < 1 || count > 4 || !sessions[0]) {
            throw std::invalid_argument("invalid Bailing MTP draft batch arguments");
        }
        const auto& model = static_cast<vf::Session*>(sessions[0])->model;
        if (!model.bailing) {
            throw std::invalid_argument("Bailing MTP draft batch requires a Bailing model");
        }
        vf::precision::Scope scope(vf::call_context(&model, vf::precision::exact,
                                                    vf::precision::Phase::decode, nullptr, count));
        std::array<vf::bailing::MtpDraftLane, 4> draft_lanes{};
        for (size_t i = 0; i < count; ++i) {
            if (!sessions[i]) {
                throw std::invalid_argument("invalid Bailing MTP draft batch session");
            }
            auto& state = *static_cast<vf::Session*>(sessions[i]);
            if (&state.model != &model || !state.bailing ||
                std::any_of(sessions, sessions + i, [&](void* earlier) { return earlier == sessions[i]; })) {
                throw std::invalid_argument("Bailing MTP draft batch requires distinct sessions of one model");
            }
            auto& session = *state.bailing;
            vf::bailing_validate(state, {&tokens[i], 1}, nullptr, 1);
            if (!session.mtp_enabled || !session.has_last_hidden() || session.position() <= 0) {
                throw std::invalid_argument("Bailing MTP is not ready");
            }
            if (session.mla_kv(session.config().num_hidden_layers).length() < session.position() - 1) {
                throw std::invalid_argument("Bailing MTP draft KV is behind trunk position");
            }
            draft_lanes[i] = {
                &session,
                &session.last_hidden(),
                static_cast<int32_t>(tokens[i]),
                session.position() - 1,
            };
        }
        const auto results = vf::bailing::forward_mtp_draft_batch(
            *model.bailing, {draft_lanes.data(), count}, vf::precision::exact);
        for (size_t i = 0; i < count; ++i) {
            drafts[i] = static_cast<uint32_t>(results[i].draft_token);
            auto& session = *static_cast<vf::Session*>(sessions[i])->bailing;
            ++session.mtp_stats[0];
            ++session.mtp_stats[5];
        }
    });
}

extern "C" int vf_bailing_mtp_verify_batch(const vf::MtpLane* lanes, size_t count, vf::MtpStep* out,
                                           uint32_t plan, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!lanes || !out || count < 1 || count > 4 || !lanes[0].session || plan != vf::precision::exact) {
            throw std::invalid_argument("invalid Bailing MTP verify batch arguments");
        }
        const auto& model = lanes[0].session->model;
        if (!model.bailing) {
            throw std::invalid_argument("Bailing MTP verify batch requires a Bailing model");
        }
        vf::precision::Scope scope(vf::call_context(&model, plan, vf::precision::Phase::decode, nullptr, count));
        if (count == 1) {
            const auto& lane = lanes[0];
            if (!lane.session->bailing) {
                throw std::invalid_argument("Bailing MTP verify batch requires a Bailing session");
            }
            const int rows = static_cast<int>(std::min<uint32_t>(lane.max_rows, vf::flash_mtp::max_verify_rows));
            vf::verify_bailing_lane(*lane.session, lane.tok0, lane.draft1, lane.position, rows, out[0]);
            ++vf::mtp_batch_steps_by_width[count];
            return;
        }
        std::array<std::array<int32_t, 2>, 4> ids{};
        std::array<vf::bailing::PrefillLane, 4> verify_lanes{};
        std::array<std::span<const uint32_t>, 4> lane_stops{};
        for (size_t i = 0; i < count; ++i) {
            const auto& lane = lanes[i];
            if (!lane.session || &lane.session->model != &model || !lane.session->bailing ||
                std::any_of(lanes, lanes + i, [&](const auto& earlier) { return earlier.session == lane.session; })) {
                throw std::invalid_argument("Bailing MTP verify batch requires distinct sessions of one model");
            }
            auto& state = *lane.session;
            auto& session = *state.bailing;
            const uint32_t pair[] = {lane.tok0, lane.draft1};
            vf::bailing_validate(state, pair, nullptr, 1);
            if (lane.position != session.position() || !session.mtp_enabled ||
                session.mla_kv(session.config().num_hidden_layers).length() != lane.position) {
                throw std::invalid_argument("Bailing MTP draft is not aligned");
            }
            ids[i] = {static_cast<int32_t>(lane.tok0), static_cast<int32_t>(lane.draft1)};
            verify_lanes[i] = {&session, {ids[i].data(), 2}};
            lane_stops[i] = state.stop_ids;
        }
        const auto results = vf::bailing::forward_mtp_verify_batch(
            *model.bailing, {verify_lanes.data(), count}, vf::precision::exact, {}, {lane_stops.data(), count});
        for (size_t i = 0; i < count; ++i) {
            const auto& res = results[i];
            out[i].count = res.kept_inputs;
            out[i].draft = UINT32_MAX;
            std::copy(res.emitted.begin(), res.emitted.end(), out[i].tokens);
            const uint32_t pair[] = {lanes[i].tok0, lanes[i].draft1};
            lanes[i].session->append_bailing_copy({pair, static_cast<size_t>(res.kept_inputs)});
            auto& session = *lanes[i].session->bailing;
            if (session.mtp_enabled) {
                ++session.mtp_stats[1];
                session.mtp_stats[2] += res.accepted_drafts;
                session.mtp_stats[3] += res.kept_inputs;
            }
        }
        ++vf::mtp_batch_steps_by_width[count];
    });
}

extern "C" int vf_bailing_mtp_stats(const void* handle, uint64_t* out, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!handle || !out) throw std::invalid_argument("invalid Bailing MTP stats arguments");
        const auto& state = static_cast<const vf::Session*>(handle)->bailing.value();
        std::copy_n(state.mtp_stats, 6, out);
        out[6] = state.mtp_enabled && state.has_last_hidden();
        out[7] = 0;
    });
}

// Start an MTP timeline. Call before the session's prefill. Options are read
// from VESPERFORGE_MTP_DRAFT_VOCAB, VESPERFORGE_MTP_HIDDEN and
// VESPERFORGE_MTP_PAIR_SDPA.
extern "C" int vf_text_mtp_enable(void* handle, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& session = *static_cast<vf::Session*>(handle);
        const auto& model = session.model;
        if (session.ernie55) {
            if (!model.ernie55->dspark || session.ernie55->position() != 0) {
                throw std::invalid_argument("enable ERNIE 5.5 DSpark before prefill with draft weights loaded");
            }
            return;
        }
        if (session.inkling2) {
            if (!model.inkling2->mtp || session.inkling2->position() != 0) {
                throw std::invalid_argument("enable Inkling 2 DSpark before prefill with draft weights loaded");
            }
            return;
        }
        if (session.bailing) {
            if (!model.bailing->mtp || session.bailing->position() != 0) {
                throw std::invalid_argument("enable Bailing MTP before prefill with NextN weights loaded");
            }
            session.bailing->mtp_enabled = true;
            // Set VESPERFORGE_COPY_DRAFT=0 to verify only the NextN draft pair.
            if (vf::copy_draft_enabled()) {
                session.bailing_copy.emplace();
                session.bailing_copy_base = 0;
            }
            return;
        }
        if (model.glm) {
            if (!model.mtp_requested || !model.glm_nextn || model.glm_mtp_eos.empty()) {
                throw std::invalid_argument("the model was loaded without its GLM NextN head");
            }
            session.glm_mtp_state.emplace(session.context_len);
            return;
        }
        if (!model.dense_27b) {
            if (!model.mtp_requested || !model.flash_mtp) {
                throw std::invalid_argument("the model was loaded without MTP weights");
            }
            session.flash_mtp.emplace(session.context_len);
            if (session.flash_dflash2) {
                session.flash_dflash2->invalidate();
            }
            return;
        }
        if (!model.mtp_requested || !model.weights.has("language_model.mtp.fc.weight")) {
            throw std::invalid_argument("the model was loaded without MTP weights");
        }
        session.mtp.emplace(vf::qwen27_mtp::State{.options = vf::qwen27_mtp::Options::from_env()});
        session.mtp->kv.max_capacity = session.context_len;
        if (session.qwen27_dflash2) {
            const bool was_valid = session.qwen27_dflash2->valid;
            session.qwen27_dflash2->invalidate();
            if (was_valid && session.history_copy) {
                session.history_copy->restart(0);
            }
        }
    });
}

// Propose the token after `token`, which follows the newest trunk row.
extern "C" int vf_text_mtp_draft(void* session, uint32_t token, uint32_t* draft,
                                 char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& state = *static_cast<vf::Session*>(session);
        vf::precision::Scope scope(vf::call_context(&state.model, vf::precision::exact,
                                                    vf::precision::Phase::decode, nullptr, 0));
        if (state.bailing) {
            auto& session = *state.bailing;
            vf::bailing_validate(state, {&token, 1}, nullptr, 1);
            if (!session.mtp_enabled || !session.has_last_hidden() || session.position() <= 0) {
                throw std::invalid_argument("Bailing MTP is not ready");
            }
            if (session.mla_kv(session.config().num_hidden_layers).length() < session.position() - 1) {
                throw std::invalid_argument("Bailing MTP draft KV is behind trunk position");
            }
            auto result = vf::bailing::forward_mtp_draft(*state.model.bailing, session, session.last_hidden(),
                                                        static_cast<int32_t>(token), session.position() - 1);
            *draft = result.draft_token;
            ++session.mtp_stats[0];
            ++session.mtp_stats[5];
            return;
        }
        if (state.flash_mtp) {
            *draft = vf::flash_mtp_draft(state, token);
            return;
        }
        *draft = vf::mtp_draft(state, token);
    });
}

// Verify [tok0, draft1]. `logits` may be null or hold 2 x vocab FP32 scores. A Flash session
// without logits adds copy rows up to `max_rows` (the tokens the caller can still take).
// A non-null `probabilities` receives one top-token probability per committed row and
// provides max_verify_rows floats per lane. This readout is for greedy verification.
extern "C" int vf_text_verify_mtp2_constrained(void* session, uint32_t tok0, uint32_t draft1, int32_t position,
                                               uint32_t max_rows, vf::MtpStep* step, float* logits, size_t vocab,
                                               uint32_t plan, float* probabilities,
                                               const vf::GreedyGrammarOracle* grammar,
                                               char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (logits && probabilities) {
            throw std::invalid_argument("MTP verification cannot combine logits and probabilities readouts");
        }
        if (max_rows < 2) {
            throw std::invalid_argument("MTP verification needs room for two rows");
        }
        const bool has_grammar = grammar != nullptr && static_cast<bool>(*grammar);
        if (has_grammar && (logits || probabilities)) {
            throw std::invalid_argument("constrained MTP verification does not support logits or probabilities readout");
        }
        auto& state = *static_cast<vf::Session*>(session);
        vf::precision::Scope scope(vf::call_context(&state.model, plan,
                                                    vf::precision::Phase::decode, nullptr, 1));
        const bool candidate = (plan & (vf::precision::c_verify_nax_qmv | vf::precision::c_verify_nax_sdpa)) != 0;
        if (candidate && !logits && !has_grammar) {
            const vf::MtpLane lane{&state, tok0, draft1, position, max_rows};
            if (state.flash_mtp) {
                vf::verify_flash_mtp_lanes({&lane, 1}, {step, 1}, probabilities);
            } else {
                vf::verify_qwen27_mtp_lanes({&lane, 1}, {step, 1}, probabilities);
            }
            return;
        }
        if (candidate && !logits && has_grammar) {
            try {
                if (state.flash_mtp) {
                    vf::verify_flash_mtp2(state, tok0, draft1, position, *step, {},
                                          static_cast<int>(std::min<uint32_t>(max_rows, vf::flash_mtp::max_verify_rows)),
                                          nullptr, grammar);
                } else {
                    vf::verify_mtp2(state, tok0, draft1, position, *step, {}, nullptr, grammar);
                }
            } catch (const vf::NonFiniteMtpLogits&) {
                state.leave_mtp();
                *step = {{}, 0, UINT32_MAX};
            }
            return;
        }
        if (state.flash_mtp) {
            vf::verify_flash_mtp2(state, tok0, draft1, position, *step,
                                  {logits, logits ? 2 * vocab : 0},
                                  static_cast<int>(std::min<uint32_t>(max_rows, vf::flash_mtp::max_verify_rows)),
                                  probabilities, has_grammar ? grammar : nullptr);
            return;
        }
        vf::verify_mtp2(state, tok0, draft1, position, *step, {logits, logits ? 2 * vocab : 0},
                        probabilities, has_grammar ? grammar : nullptr);
    });
}

extern "C" int vf_text_verify_mtp2(void* session, uint32_t tok0, uint32_t draft1, int32_t position,
                                   uint32_t max_rows, vf::MtpStep* step, float* logits, size_t vocab,
                                   uint32_t plan, float* probabilities, char* error, size_t capacity) noexcept {
    return vf_text_verify_mtp2_constrained(session, tok0, draft1, position, max_rows, step, logits, vocab,
                                           plan, probabilities, nullptr, error, capacity);
}

extern "C" int vf_text_mtp_draft_sampled(void* session, uint32_t token,
                                         const vf::sampling::Params* sample,
                                         const uint32_t* mask, size_t mask_words,
                                         const uint32_t* seen, size_t seen_words,
                                         uint32_t* draft, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!sample || !draft) {
            throw std::invalid_argument("sampled MTP draft requires sample parameters and output pointer");
        }
        auto& state = *static_cast<vf::Session*>(session);
        vf::precision::Scope scope(vf::call_context(&state.model, vf::precision::exact,
                                                    vf::precision::Phase::decode, nullptr, 0));
        const std::span<const uint32_t> mask_span{mask, mask ? mask_words : 0};
        const std::span<const uint32_t> seen_span{seen, seen ? seen_words : 0};
        if (state.flash_mtp) {
            *draft = vf::flash_mtp_draft_sampled(state, token, *sample, mask_span, seen_span);
            return;
        }
        if (state.mtp) {
            *draft = vf::qwen27_mtp_draft_sampled(state, token, *sample, mask_span, seen_span);
            return;
        }
        throw std::invalid_argument("sampled MTP draft is unsupported for this model");
    });
}

extern "C" int vf_text_verify_mtp2_sampled(void* session, uint32_t tok0, uint32_t draft1, int32_t position,
                                           uint32_t max_rows, const vf::sampling::Params* sample,
                                           const uint32_t* seen0, size_t seen0_words,
                                           const vf::GreedyGrammarOracle* grammar, uint32_t plan,
                                           vf::MtpStep* step, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!sample || !step) {
            throw std::invalid_argument("sampled MTP verification requires sample parameters and output step");
        }
        if ((plan & (vf::precision::c_verify_nax_qmv | vf::precision::c_verify_nax_sdpa)) != 0) {
            throw std::invalid_argument("sampled MTP verification forbids greedy NAX decode flags");
        }
        auto& state = *static_cast<vf::Session*>(session);
        vf::precision::Scope scope(vf::call_context(&state.model, plan,
                                                    vf::precision::Phase::decode, nullptr, 1));
        const std::span<const uint32_t> seen_span{seen0, seen0 ? seen0_words : 0};
        const bool has_grammar = grammar != nullptr && static_cast<bool>(*grammar);
        if (state.flash_mtp) {
            vf::verify_flash_mtp2_sampled(state, tok0, draft1, position, max_rows, *sample, seen_span,
                                          *step, has_grammar ? grammar : nullptr);
            return;
        }
        if (state.mtp) {
            vf::verify_mtp2_sampled(state, tok0, draft1, position, max_rows, *sample, seen_span,
                                    *step, has_grammar ? grammar : nullptr);
            return;
        }
        throw std::invalid_argument("sampled MTP verification is unsupported for this model");
    });
}

extern "C" int vf_text_verify_mtp2_sampled_batch(const vf::SampledMtpLane* lanes, size_t count,
                                                 uint32_t plan, vf::MtpStep* steps,
                                                 char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!lanes || !steps || count < 1 || count > 4 || !lanes[0].session) {
            throw std::invalid_argument("sampled MTP batch requires 1 to 4 drafted sessions");
        }
        if ((plan & (vf::precision::c_verify_nax_qmv | vf::precision::c_verify_nax_sdpa)) != 0) {
            throw std::invalid_argument("sampled MTP verification forbids greedy NAX decode flags");
        }
        const auto& model = lanes[0].session->model;
        vf::precision::Scope scope(vf::call_context(&model, plan,
                                                    vf::precision::Phase::decode, nullptr, count));
        if (lanes[0].session->flash_mtp) {
            vf::verify_flash_mtp_sampled_lanes({lanes, count}, {steps, count});
            return;
        }
        if (lanes[0].session->mtp) {
            vf::verify_qwen27_mtp_sampled_lanes({lanes, count}, {steps, count});
            return;
        }
        throw std::invalid_argument("sampled MTP verification is unsupported for this model");
    });
}

// Width-W Flash MTP verification (`lanes` drafted sessions, W = 1..4), one MtpStep per lane.
// A non-finite lane keeps its input frontier and returns count=0, draft=UINT32_MAX.
extern "C" int vf_flash_verify_mtp2_batch(const vf::MtpLane* lanes, size_t count, vf::MtpStep* steps,
                                          uint32_t plan, float* probabilities, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        const auto* model = lanes && count > 0 && lanes[0].session ? &lanes[0].session->model : nullptr;
        vf::precision::Scope scope(vf::call_context(model, plan,
                                                    vf::precision::Phase::decode, nullptr, count));
        vf::verify_flash_mtp_lanes({lanes, count}, {steps, count}, probabilities);
    });
}

extern "C" int vf_qwen27_verify_mtp2_batch(const vf::MtpLane* lanes, size_t count, vf::MtpStep* steps,
                                           uint32_t plan, float* probabilities, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        const auto* model = lanes && count > 0 && lanes[0].session ? &lanes[0].session->model : nullptr;
        vf::precision::Scope scope(vf::call_context(model, plan,
                                                    vf::precision::Phase::decode, nullptr, count));
        vf::verify_qwen27_mtp_lanes({lanes, count}, {steps, count}, probabilities);
    });
}

extern "C" bool vf_text_model_has_nax_verify(const void* handle) noexcept {
    const auto* model = static_cast<const vf::Model*>(handle);
    try {
        return model && !model->glm && model->weights.ensure_nax_verify_qmv_ready();
    } catch (...) {
        return false;
    }
}

extern "C" bool vf_text_model_has_nax_sdpa(const void* handle) noexcept {
    const auto* model = static_cast<const vf::Model*>(handle);
    try {
        return model && ((model->dense_27b && vf::qwen27_pair_sdpa::nax_available()) ||
                         (model->inkling2 && vf::inkling2::nax_sdpa_available()));
    } catch (...) {
        return false;
    }
}

extern "C" bool vf_text_model_has_inkling2_rot4_kv(const void* handle) noexcept {
    const auto* model = static_cast<const vf::Model*>(handle);
    try {
        return model && model->inkling2 && vf::inkling2::rot4_kv_available();
    } catch (...) {
        return false;
    }
}

extern "C" bool vf_text_model_has_qwen27_dflash2_nax_qmv(const void* handle) noexcept {
    const auto* model = static_cast<const vf::Model*>(handle);
    try {
        return model && model->has_qwen27_dflash2_nax_qmv();
    } catch (...) {
        return false;
    }
}

extern "C" void vf_nax_verify_qmv_counts(uint64_t* out) noexcept {
    if (!out) {
        return;
    }
    std::copy_n(vf::nax_verify_qmv::calls.begin(), vf::nax_verify_qmv::calls.size(), out);
}

extern "C" uint64_t vf_nax_verify_qmv_wide_calls() noexcept {
    return vf::nax_verify_qmv::wide_calls;
}

extern "C" void vf_nax_verify_sdpa_counts(uint64_t* out, size_t len) noexcept {
    if (!out) {
        return;
    }
    const size_t n = std::min(len, vf::qwen27_pair_sdpa::nax_calls.size());
    for (size_t i = 0; i < n; ++i) {
        out[i] = vf::qwen27_pair_sdpa::nax_calls[i] + vf::inkling2::nax_sdpa_calls[i];
    }
}

extern "C" void vf_flash_mtp_batch_counts(uint64_t* out) noexcept {
    std::copy_n(vf::mtp_batch_steps_by_width.begin(), 5, out);
}

extern "C" int vf_glm_mtp_draft_p(void* handle, uint32_t token, uint32_t* output,
                                  uint32_t flags, uint32_t interval,
                                  char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& session = *static_cast<vf::Session*>(handle);
        const auto& model = session.model;
        if (!session.glm_mtp_state || !model.glm_nextn || !output || !interval ||
            token >= vf::glm53::vocabulary) {
            throw std::invalid_argument("invalid GLM NextN draft");
        }
        vf::precision::Scope exact(vf::call_context(&model, vf::precision::exact,
                                                    vf::precision::Phase::decode,
                                                    nullptr, 1, &session));
        std::optional<vf::mx::config::ScopedUpdate> tf32;
        vf::glm_exact_fp32_scope(tf32);
        const vf::DecodeHotWeightsScope hot(model.weights, true, 1, false);
        const vf::glm_schedule::Decode schedule(flags, interval);
        *output = vf::glm_mtp::draft(model.weights, *model.glm_nextn, *session.glm_mtp_state,
                                     token, vf::glm_embedding(model, {&token, 1}), schedule);
    });
}

extern "C" int vf_glm_verify_mtp2_p(void* handle, uint32_t tok0, uint32_t draft1, int32_t consumed,
                                    vf::MtpStep* output, uint32_t flags, uint32_t interval,
                                    char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        auto& session = *static_cast<vf::Session*>(handle);
        const auto& model = session.model;
        if (!model.glm || !model.glm_nextn || !session.glm_mtp_state || !output || !interval) {
            throw std::invalid_argument("invalid GLM NextN verification");
        }
        vf::precision::Scope exact(vf::call_context(&model, vf::precision::exact,
                                                    vf::precision::Phase::decode,
                                                    nullptr, 1, &session));
        std::optional<vf::mx::config::ScopedUpdate> tf32;
        vf::glm_exact_fp32_scope(tf32);
        const vf::DecodeHotWeightsScope hot(model.weights, true, 2, false);
        vf::glm_schedule::Decode schedule(flags, interval);
        std::vector<uint32_t> stops = model.glm_mtp_eos;
        stops.insert(stops.end(), session.stop_ids.begin(), session.stop_ids.end());
        const auto step = vf::glm_mtp::verify_mtp2(model.weights, *model.glm, *model.glm_nextn,
            session.glm, *session.glm_mtp_state, tok0, draft1, consumed, session.context_len,
            stops, schedule, [&](std::span<const uint32_t> ids) {
                return vf::glm_embedding(model, ids);
            });
        *output = {{step.tokens[0], step.tokens[1]}, step.count, step.next_draft};
    });
}

extern "C" int vf_glm_verify_mtp2_batch_p(const vf::MtpLane* lanes, size_t count, vf::MtpStep* steps,
                                          uint32_t flags, uint32_t interval,
                                          char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!lanes || count == 0 || count > 4 || !steps || !interval || !lanes[0].session) {
            throw std::invalid_argument("invalid GLM NextN batch verification");
        }
        const auto& model = lanes[0].session->model;
        if (!model.glm || !model.glm_nextn) {
            throw std::invalid_argument("invalid GLM NextN model");
        }
        for (size_t n = 0; n < count; ++n) {
            if (lanes[n].max_rows < 2) {
                throw std::invalid_argument("GLM NextN MTP verification needs room for two rows");
            }
            if (!lanes[n].session || &lanes[n].session->model != &model ||
                !lanes[n].session->glm_mtp_state ||
                std::any_of(lanes, lanes + n,
                            [&](const vf::MtpLane& earlier) { return earlier.session == lanes[n].session; })) {
                throw std::invalid_argument("invalid GLM NextN batch lane");
            }
        }
        vf::precision::Scope exact(vf::call_context(&model, vf::precision::exact,
                                                    vf::precision::Phase::decode,
                                                    nullptr, count, lanes[0].session));
        std::optional<vf::mx::config::ScopedUpdate> tf32;
        vf::glm_exact_fp32_scope(tf32);
        const vf::DecodeHotWeightsScope hot(model.weights, true, 2 * count, false);
        vf::glm_schedule::Decode schedule(flags, interval);
        std::vector<vf::glm_mtp::BatchVerifyLane> batch_lanes;
        batch_lanes.reserve(count);
        std::vector<std::vector<uint32_t>> lane_stops(count);
        for (size_t n = 0; n < count; ++n) {
            auto& s = *lanes[n].session;
            lane_stops[n] = model.glm_mtp_eos;
            lane_stops[n].insert(lane_stops[n].end(), s.stop_ids.begin(), s.stop_ids.end());
            batch_lanes.push_back({s.glm, &*s.glm_mtp_state, lanes[n].tok0,
                                   lanes[n].draft1, lanes[n].position, s.context_len,
                                   lane_stops[n]});
        }
        const auto out = vf::glm_mtp::verify_mtp2_batch(
            model.weights, *model.glm, *model.glm_nextn, batch_lanes, schedule,
            [&](std::span<const uint32_t> ids) { return vf::glm_embedding(model, ids); });
        for (size_t n = 0; n < count; ++n) {
            steps[n] = {{out[n].tokens[0], out[n].tokens[1]}, out[n].count, out[n].next_draft};
        }
        ++vf::mtp_batch_steps_by_width[count];
    });
}

extern "C" int vf_glm_mtp_draft_sampled_p(void* session, uint32_t token,
                                          const vf::sampling::Params* sample,
                                          const uint32_t* mask, size_t mask_words,
                                          const uint32_t* seen, size_t seen_words,
                                          uint32_t* draft, uint32_t flags, uint32_t interval,
                                          char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!session || !sample || !draft || !interval) {
            throw std::invalid_argument("invalid GLM NextN sampled draft");
        }
        auto& state = *static_cast<vf::Session*>(session);
        const auto& model = state.model;
        if (!state.glm_mtp_state || !model.glm_nextn || token >= vf::glm53::vocabulary) {
            throw std::invalid_argument("invalid GLM NextN sampled draft");
        }
        vf::precision::Scope exact(vf::call_context(&model, vf::precision::exact,
                                                    vf::precision::Phase::decode,
                                                    nullptr, 1, &state));
        std::optional<vf::mx::config::ScopedUpdate> tf32;
        vf::glm_exact_fp32_scope(tf32);
        const vf::DecodeHotWeightsScope hot(model.weights, true, 1, false);
        const vf::glm_schedule::Decode schedule(flags, interval);
        const std::span<const uint32_t> mask_span{mask, mask ? mask_words : 0};
        const std::span<const uint32_t> seen_span{seen, seen ? seen_words : 0};
        *draft = vf::glm_mtp::draft_sampled(
            model.weights, *model.glm_nextn, *state.glm_mtp_state, token,
            vf::glm_embedding(model, {&token, 1}), *sample, mask_span, seen_span, schedule);
    });
}

extern "C" int vf_glm_verify_mtp2_sampled_p(void* session, uint32_t tok0, uint32_t draft1,
                                            int32_t consumed, uint32_t max_rows,
                                            const vf::sampling::Params* sample,
                                            const uint32_t* seen0, size_t seen0_words,
                                            const vf::GreedyGrammarOracle* grammar, uint32_t plan,
                                            vf::MtpStep* step, uint32_t flags, uint32_t interval,
                                            char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!session || !sample || !step || !interval) {
            throw std::invalid_argument("invalid GLM NextN sampled verification");
        }
        if (plan != vf::precision::exact) {
            throw std::invalid_argument("GLM NextN sampled verification requires exact precision plan");
        }
        auto& state = *static_cast<vf::Session*>(session);
        const auto& model = state.model;
        if (!model.glm || !model.glm_nextn || !state.glm_mtp_state) {
            throw std::invalid_argument("invalid GLM NextN sampled verification");
        }
        vf::precision::Scope exact(vf::call_context(&model, vf::precision::exact,
                                                    vf::precision::Phase::decode,
                                                    nullptr, 1, &state));
        std::optional<vf::mx::config::ScopedUpdate> tf32;
        vf::glm_exact_fp32_scope(tf32);
        const vf::DecodeHotWeightsScope hot(model.weights, true, 2, false);
        vf::glm_schedule::Decode schedule(flags, interval);
        std::vector<uint32_t> stops = model.glm_mtp_eos;
        stops.insert(stops.end(), state.stop_ids.begin(), state.stop_ids.end());
        const std::span<const uint32_t> seen_span{seen0, seen0 ? seen0_words : 0};
        const bool has_grammar = grammar != nullptr && static_cast<bool>(*grammar);
        const auto out = vf::glm_mtp::verify_mtp2_sampled(
            model.weights, *model.glm, *model.glm_nextn, state.glm, *state.glm_mtp_state,
            tok0, draft1, consumed, state.context_len, max_rows, *sample, seen_span, stops,
            schedule,
            [&](std::span<const uint32_t> ids) { return vf::glm_embedding(model, ids); },
            has_grammar ? grammar : nullptr);
        *step = {{out.tokens[0], out.tokens[1]}, out.count, out.next_draft};
    });
}

extern "C" int vf_glm_verify_mtp2_sampled_batch_p(const vf::SampledMtpLane* lanes, size_t count,
                                                  uint32_t plan, vf::MtpStep* steps,
                                                  uint32_t flags, uint32_t interval,
                                                  char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!lanes || count == 0 || count > 4 || !steps || !interval || !lanes[0].session) {
            throw std::invalid_argument("invalid GLM NextN batch sampled verification");
        }
        if (plan != vf::precision::exact) {
            throw std::invalid_argument("GLM NextN sampled verification requires exact precision plan");
        }
        const auto& model = lanes[0].session->model;
        if (!model.glm || !model.glm_nextn) {
            throw std::invalid_argument("invalid GLM NextN model");
        }
        for (size_t n = 0; n < count; ++n) {
            if (lanes[n].max_rows < 2) {
                throw std::invalid_argument("GLM NextN MTP verification needs room for two rows");
            }
            if (!lanes[n].session || &lanes[n].session->model != &model ||
                !lanes[n].session->glm_mtp_state ||
                std::any_of(lanes, lanes + n, [&](const vf::SampledMtpLane& earlier) {
                    return earlier.session == lanes[n].session;
                })) {
                throw std::invalid_argument("invalid GLM NextN batch lane");
            }
        }
        vf::precision::Scope exact(vf::call_context(&model, vf::precision::exact,
                                                    vf::precision::Phase::decode,
                                                    nullptr, count, lanes[0].session));
        std::optional<vf::mx::config::ScopedUpdate> tf32;
        vf::glm_exact_fp32_scope(tf32);
        const vf::DecodeHotWeightsScope hot(model.weights, true, 2 * count, false);
        vf::glm_schedule::Decode schedule(flags, interval);
        std::vector<vf::glm_mtp::BatchSampledVerifyLane> batch_lanes;
        batch_lanes.reserve(count);
        std::vector<std::vector<uint32_t>> lane_stops(count);
        for (size_t n = 0; n < count; ++n) {
            auto& s = *lanes[n].session;
            lane_stops[n] = model.glm_mtp_eos;
            lane_stops[n].insert(lane_stops[n].end(), s.stop_ids.begin(), s.stop_ids.end());
            const std::span<const uint32_t> seen_span{
                lanes[n].seen0, lanes[n].seen0 ? lanes[n].seen0_words : 0};
            batch_lanes.push_back({s.glm, &*s.glm_mtp_state, lanes[n].tok0, lanes[n].draft1,
                                   lanes[n].position, s.context_len, lanes[n].max_rows,
                                   lanes[n].sample, seen_span, lane_stops[n]});
        }
        size_t active_width = 0;
        const auto out = vf::glm_mtp::verify_mtp2_sampled_batch(
            model.weights, *model.glm, *model.glm_nextn, batch_lanes, schedule,
            [&](std::span<const uint32_t> ids) { return vf::glm_embedding(model, ids); },
            &active_width);
        for (size_t n = 0; n < count; ++n) {
            steps[n] = {{out[n].tokens[0], out[n].tokens[1]}, out[n].count, out[n].next_draft};
        }
        if (active_width > 0) {
            ++vf::mtp_batch_steps_by_width[active_width];
        }
    });
}

// drafts, verify_steps, accepted, committed, folded_rows, draft_rows, valid, norm_repairs.
extern "C" void vf_text_mtp_stats(const void* handle, uint64_t* out) noexcept {
    const auto& session = *static_cast<const vf::Session*>(handle);
    std::fill_n(out, 8, 0);
    out[7] = static_cast<uint64_t>(session.model.mtp_norm_repairs);
    if (session.glm_mtp_state) {
        const auto& head = *session.glm_mtp_state;
        const auto& stats = head.stats;
        out[0] = stats.drafts;
        out[1] = stats.verify_steps;
        out[2] = stats.accepted;
        out[3] = stats.committed;
        out[4] = stats.folded_rows;
        out[5] = stats.draft_rows;
        out[6] = head.valid;
        return;
    }
    if (session.flash_mtp) {
        const auto& stats = session.flash_mtp->stats;
        out[0] = stats.drafts;
        out[1] = stats.verify_steps;
        out[2] = stats.accepted;
        out[3] = stats.committed;
        out[4] = stats.folded_rows;
        out[5] = stats.draft_rows;
        out[6] = session.flash_mtp->valid;
        return;
    }
    if (!session.mtp) {
        return;
    }
    const auto& stats = session.mtp->stats;
    out[0] = stats.drafts;
    out[1] = stats.verify_steps;
    out[2] = stats.accepted;
    out[3] = stats.committed;
    out[4] = stats.folded_rows;
    out[5] = stats.draft_rows;
    out[6] = session.mtp->valid;
}

// Whether the next decode step of this session can draft: an MTP timeline that follows
// the trunk and holds its newest row. Rollback or failed readout ends it.
extern "C" bool vf_text_mtp_ready(const void* handle) noexcept {
    const auto& session = *static_cast<const vf::Session*>(handle);
    if (session.glm_mtp_state) {
        return session.glm_mtp_state->valid && session.glm_mtp_state->pending.has_value();
    }
    if (session.flash_mtp) {
        return session.flash_mtp->valid && session.flash_mtp->pending.has_value();
    }
    return session.mtp && session.mtp->valid && session.mtp->pending.has_value();
}

extern "C" int vf_text_model_load_dflash2(
    void* handle,
    const char* safetensors_path,
    int32_t num_hidden_layers,
    int32_t block_size,
    int32_t hidden_size,
    int32_t intermediate_size,
    int32_t num_attention_heads,
    int32_t num_key_value_heads,
    int32_t head_dim,
    int32_t sliding_window,
    int32_t conv_kernel_size,
    int32_t conv_group_size,
    int32_t selector_rank,
    int32_t selector_top_k,
    int32_t vocab_size,
    int32_t valid_vocab_size,
    int32_t mask_token_id,
    int32_t max_position_embeddings,
    float rope_theta,
    float rms_norm_eps,
    float final_logit_softcapping,
    bool is_causal,
    const int32_t* target_layer_ids,
    size_t target_layer_count,
    uint8_t tap_adapter,
    uint8_t quant,
    uint64_t* out_resident_bytes,
    char* error,
    size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!handle || !safetensors_path || !*safetensors_path ||
            !target_layer_ids || target_layer_count == 0) {
            throw std::invalid_argument("invalid DFlash2 model load arguments");
        }
        auto& model = *static_cast<vf::Model*>(handle);
        if (model.dflash2_model) {
            throw std::logic_error("external DFlash2 draft is already loaded");
        }
        if (model.glm || model.deepseek || model.bailing || model.ernie55 || model.nemochonk) {
            throw std::invalid_argument(
                "external DFlash2 drafting supports only Qwen4, Flash-Next, Qwen3.8-27B, and Inkling-2");
        }
        if (model.inkling2 && model.inkling2->mtp) {
            throw std::logic_error("external DFlash2 draft cannot be combined with built-in DSpark");
        }
        if (tap_adapter > static_cast<uint8_t>(vf::dflash2::TapAdapter::InklingUnrolled)) {
            throw std::invalid_argument("invalid DFlash2 tap adapter");
        }
        if (quant > static_cast<uint8_t>(vf::dflash2::DraftQuant::Q4)) {
            throw std::invalid_argument("invalid DFlash2 quantization mode");
        }
        vf::dflash2::DFlash2Config cfg;
        cfg.num_hidden_layers = num_hidden_layers;
        cfg.block_size = block_size;
        cfg.hidden_size = hidden_size;
        cfg.intermediate_size = intermediate_size;
        cfg.num_attention_heads = num_attention_heads;
        cfg.num_key_value_heads = num_key_value_heads;
        cfg.head_dim = head_dim;
        cfg.sliding_window = sliding_window;
        cfg.conv_kernel_size = conv_kernel_size;
        cfg.conv_group_size = conv_group_size;
        cfg.selector_rank = selector_rank;
        cfg.selector_top_k = selector_top_k;
        cfg.vocab_size = vocab_size;
        cfg.valid_vocab_size = valid_vocab_size;
        cfg.mask_token_id = mask_token_id;
        cfg.max_position_embeddings = max_position_embeddings;
        cfg.rope_theta = rope_theta;
        cfg.rms_norm_eps = rms_norm_eps;
        cfg.final_logit_softcapping = final_logit_softcapping;
        cfg.is_causal = is_causal;
        cfg.tap_adapter = static_cast<vf::dflash2::TapAdapter>(tap_adapter);
        cfg.target_layer_ids.assign(target_layer_ids, target_layer_ids + target_layer_count);
        if (model.inkling2) {
            const auto& ink_cfg = model.inkling2->config;
            if (cfg.valid_vocab_size <= 0) {
                cfg.valid_vocab_size = ink_cfg.unpadded_vocab_size;
            } else if (cfg.valid_vocab_size != ink_cfg.unpadded_vocab_size) {
                throw std::invalid_argument(
                    "DFlash2 valid_vocab_size does not match Inkling-2 unpadded vocabulary");
            }
            if (cfg.mask_token_id >= ink_cfg.unpadded_vocab_size) {
                throw std::invalid_argument(
                    "DFlash2 mask_token_id exceeds Inkling-2 unpadded vocabulary");
            }
        }
        cfg.validate();

        const int num_layers = static_cast<int>(model.layers.size());
        if (model.inkling2) {
            const auto& ink_cfg = model.inkling2->config;
            if (cfg.tap_adapter != vf::dflash2::TapAdapter::InklingUnrolled) {
                throw std::invalid_argument("Inkling-2 DFlash2 requires InklingUnrolled tap adapter");
            }
            if (cfg.hidden_size != ink_cfg.hidden_size) {
                throw std::invalid_argument("DFlash2 hidden_size does not match Inkling-2");
            }
            if (cfg.vocab_size != ink_cfg.vocab_size) {
                throw std::invalid_argument("DFlash2 vocab_size does not match Inkling-2");
            }
            const int tap_limit = ink_cfg.num_visits() + 1;
            for (size_t idx = 0; idx < cfg.target_layer_ids.size(); ++idx) {
                const int lid = cfg.target_layer_ids[idx];
                if (lid < 0 || lid >= tap_limit) {
                    throw std::invalid_argument("DFlash2 target_layer_id exceeds Inkling-2 visits");
                }
                if (idx > 0 && lid <= cfg.target_layer_ids[idx - 1]) {
                    throw std::invalid_argument(
                        "DFlash2 target_layer_ids must be strictly increasing without duplicates");
                }
            }
        } else if (model.dense_27b) {
            if (cfg.tap_adapter != vf::dflash2::TapAdapter::SingleStreamPostLayer) {
                throw std::invalid_argument("Qwen3.8-27B DFlash2 requires SingleStreamPostLayer tap adapter");
            }
            if (cfg.hidden_size != vf::qwen35::hidden_size) {
                throw std::invalid_argument("DFlash2 hidden_size does not match Qwen3.8-27B");
            }
            if (!vf::valid_qwen27_vocab_hidden(model.weights, vf::embedding_name,
                                               cfg.vocab_size, cfg.hidden_size, true) ||
                !vf::valid_qwen27_vocab_hidden(model.weights, vf::head_name,
                                               cfg.vocab_size, cfg.hidden_size, false)) {
                throw std::invalid_argument("DFlash2 target and draft hidden sizes differ");
            }
            for (int lid : cfg.target_layer_ids) {
                if (lid < 0 || lid >= num_layers) {
                    throw std::invalid_argument("DFlash2 target_layer_id exceeds Qwen3.8-27B layers");
                }
            }
        } else {
            const bool flash_next = model.flash_geom.is_80b();
            const auto adapter = flash_next ? vf::dflash2::TapAdapter::PostLayerHcMean4
                                            : vf::dflash2::TapAdapter::NextLayerHcAttnMixed;
            if ((!flash_next && !model.flash_geom.is_a3b()) || model.flash_geom.hc_count != 4 ||
                cfg.tap_adapter != adapter || cfg.is_causal == flash_next) {
                throw std::invalid_argument("Flash DFlash2 tap adapter or draft causality does not match target geometry");
            }
            if (cfg.hidden_size != model.flash_geom.hidden_size) {
                throw std::invalid_argument("DFlash2 hidden_size does not match Flash trunk");
            }
            if (cfg.vocab_size != vf::vocabulary) {
                throw std::invalid_argument("DFlash2 vocab_size does not match Flash trunk");
            }
            for (int lid : cfg.target_layer_ids) {
                if (lid < 0 || lid >= num_layers - static_cast<int>(!flash_next)) {
                    throw std::invalid_argument("Flash DFlash2 tap capture layer exceeds model layers");
                }
            }
        }

        auto [tensors, _meta] =
            vf::load_safetensors_nocache(std::filesystem::path(safetensors_path), "DFlash2 safetensors");
        auto dmodel = std::make_shared<const vf::dflash2::DFlash2Model>(
            vf::dflash2::DFlash2Model::load(cfg, std::move(tensors), static_cast<vf::dflash2::DraftQuant>(quant)));
        vf::mx::clear_cache();
        if (model.dense_27b) {
            std::vector<vf::Qwen27DFlash2Driver::Layer> q27_layers;
            q27_layers.reserve(model.layers.size());
            for (const auto& layer : model.layers) {
                q27_layers.push_back({layer.prefix, layer.linear});
            }
            model.dflash2_qwen27_layers = std::move(q27_layers);
        }
        model.dflash2_model = std::move(dmodel);
        if (out_resident_bytes) {
            *out_resident_bytes = static_cast<uint64_t>(model.dflash2_model->weights.resident_bytes());
        }
    });
}

extern "C" void vf_text_session_set_preserve_dflash_on_savepoint(void* handle, bool preserve) noexcept {
    static_cast<vf::Session*>(handle)->preserve_dflash_on_savepoint = preserve;
}

extern "C" void vf_text_session_qwen27_dflash2_bypass_backoff(void* handle) noexcept {
    if (!handle) return;
    auto& session = *static_cast<vf::Session*>(handle);
    if (auto& df = session.qwen27_dflash2) df->sentinel.bypass = true;
    if (auto& df = session.flash_dflash2) df->sentinel.bypass = true;
}

extern "C" bool vf_text_session_qwen27_dflash2_pending_inputs(
    const void* handle, uint32_t anchor, int32_t position, size_t rows, uint32_t* ids) noexcept {
    if (!handle || !ids || rows < 2) return false;
    const auto& session = *static_cast<const vf::Session*>(handle);
    if (const auto& df = session.qwen27_dflash2) {
        const bool copy_valid = df->pending_from_copy &&
            !df->sentinel.bypass && session.history_copy && vf::copy_draft_enabled();
        if (!df->has_pending_draft(position) ||
            (df->pending_from_copy ? !copy_valid : !df->sentinel.should_use_draft()) ||
            rows > static_cast<size_t>(df->model->config.block_size) ||
            df->pending_draft.draft_tokens.size() < rows - 1) return false;
        ids[0] = anchor;
        std::copy_n(df->pending_draft.draft_tokens.begin(), rows - 1, ids + 1);
        return true;
    }
    if (const auto& df = session.flash_dflash2) {
        const bool copy_valid = df->pending_from_copy &&
            !df->sentinel.bypass && session.history_copy && vf::copy_draft_enabled();
        if (!df->has_pending_draft(position) ||
            (df->pending_from_copy ? !copy_valid : !df->sentinel.should_use_draft()) ||
            rows > static_cast<size_t>(df->model->config.block_size) ||
            df->pending_draft.size() < rows - 1) return false;
        ids[0] = anchor;
        std::copy_n(df->pending_draft.begin(), rows - 1, ids + 1);
        return true;
    }
    return false;
}

extern "C" int vf_text_session_qwen27_dflash2_dual_block(
    void* handle, const uint32_t* ids, const uint32_t* targets, size_t rows, size_t commit_rows,
    int32_t position, uint32_t candidate_plan, vf::plan_compare::DualStats* out_stats,
    uint32_t* out_exact_tokens, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!handle || !ids || !targets || !out_stats || !out_exact_tokens ||
            rows < 2 || rows > 8 || !commit_rows || commit_rows > rows ||
            position < 0 || position > std::numeric_limits<int32_t>::max() - static_cast<int32_t>(rows)) {
            throw std::invalid_argument("invalid DFlash2 dual block arguments");
        }
        auto& session = *static_cast<vf::Session*>(handle);
        const auto& model = session.model;
        if (model.dense_27b && session.qwen27_dflash2 && model.dflash2_model) {
            if (candidate_plan != vf::precision::exact && candidate_plan != vf::precision::c_qwen_dflash_qmm &&
                candidate_plan != vf::precision::c_verify_nax_sdpa &&
                candidate_plan != vf::precision::c_verify_nax_qmv && candidate_plan != vf::dflash2_nax_verify) {
                throw std::invalid_argument("unsupported precision plan for Qwen27 DFlash2 dual block");
            }
            if (candidate_plan & vf::precision::c_verify_nax_qmv) {
                model.validate_qwen27_dflash2_nax();
            }
            struct Caches {
                vf::Session& session;
                std::vector<vf::qwen35::Cache> dense;
                ~Caches() {
                    for (size_t i = 0; i < dense.size(); ++i) session.layers[i].dense = std::move(dense[i]);
                }
            } caches{session, std::vector<vf::qwen35::Cache>(session.layers.size())};
            for (size_t i = 0; i < caches.dense.size(); ++i) caches.dense[i] = std::move(session.layers[i].dense);
            auto& df = *session.qwen27_dflash2;
            vf::Qwen27DFlash2Driver driver(model.weights, model.dflash2_qwen27_layers, model.rotary, *df.model);
            const vf::Qwen27DFlash2Driver::Lane lane{caches.dense, ids[0], df.pending_draft, position, {}, df.state};
            driver.dual_block(lane, {ids, rows}, {targets, commit_rows},
                vf::call_context(&model, candidate_plan, vf::precision::Phase::decode, nullptr, 0),
                {out_stats, commit_rows}, {out_exact_tokens, commit_rows});
            return;
        }
        const bool flash_family = !model.dense_27b && !model.glm && !model.inkling2 &&
            !model.deepseek && !model.bailing && !model.ernie55 && !model.nemochonk;
        if (flash_family && session.flash_dflash2 && model.dflash2_model &&
            vf::mx::default_device() == vf::mx::Device::gpu) {
            if (candidate_plan != vf::precision::exact && candidate_plan != vf::precision::c_verify_nax_qmv) {
                throw std::invalid_argument("unsupported precision plan for Flash DFlash2 dual block");
            }
            if (rows % 2 != 0) {
                throw std::invalid_argument("Flash DFlash2 dual block requires an even row count");
            }
            if (candidate_plan & vf::precision::c_verify_nax_qmv) {
                model.validate_qwen27_dflash2_nax();
            }
            const auto before = session.capture_trunk();
            try {
                vf::Array cand_scores(0.0f);
                {
                    const vf::precision::Scope scope(
                        vf::call_context(&model, candidate_plan, vf::precision::Phase::decode, nullptr, 0));
                    const uint64_t nax_before = vf::nax_verify_qmv::calls[rows];
                    vf::verify_flash_trunk_rows(
                        session, {ids, rows}, position, {}, nullptr, nullptr, nullptr, {},
                        nullptr, nullptr, &cand_scores, 0);
                    if ((candidate_plan & vf::precision::c_verify_nax_qmv) && rows == 8 &&
                        vf::nax_verify_qmv::calls[8] <= nax_before) {
                        throw std::runtime_error("DFlash2 target did not use an eight-row NAX projection");
                    }
                }
                session.restore_trunk(before);
                vf::Array exact_scores(0.0f);
                {
                    const vf::precision::Scope scope(
                        vf::call_context(&model, vf::precision::exact, vf::precision::Phase::decode, nullptr, 0));
                    vf::verify_flash_trunk_rows(
                        session, {ids, rows}, position, {}, nullptr, nullptr, nullptr, {},
                        nullptr, nullptr, &exact_scores, static_cast<int>(commit_rows));
                }
                std::array<size_t, 9> offsets{};
                std::vector<vf::Array> outputs;
                for (size_t r = 0; r < commit_rows; ++r) {
                    const int row = static_cast<int>(r);
                    auto exact_row = vf::mx::slice(exact_scores, {row, 0}, {row + 1, vf::vocabulary});
                    auto cand_row = vf::mx::slice(cand_scores, {row, 0}, {row + 1, vf::vocabulary});
                    vf::plan_compare::compare_graph(exact_row, cand_row, targets[r], outputs);
                    offsets[r + 1] = outputs.size();
                }
                vf::mx::eval(outputs);
                for (size_t r = 0; r < commit_rows; ++r) {
                    out_stats[r] = vf::plan_compare::read_comparison(
                        std::span(outputs).subspan(offsets[r], offsets[r + 1] - offsets[r]));
                    out_exact_tokens[r] = out_stats[r].exact_top1;
                }
            } catch (...) {
                session.restore_trunk(before);
                throw;
            }
            return;
        }
        throw std::invalid_argument("dual block requires Qwen27 or Flash-Next/Qwen4 with a DFlash2 draft");
    });
}

extern "C" int vf_text_session_dflash2_enable(void* handle, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!handle) {
            throw std::invalid_argument("invalid DFlash2 session handle");
        }
        auto& session = *static_cast<vf::Session*>(handle);
        const auto& model = session.model;
        if (!model.dflash2_model) {
            throw std::invalid_argument("model was loaded without external DFlash2 draft");
        }
        if (model.glm || session.deepseek || session.bailing || session.ernie55 || session.nemochonk) {
            throw std::invalid_argument("external DFlash2 drafting does not support this model family");
        }
        if (model.inkling2) {
            session.attach_inkling2_dflash2(model.dflash2_model);
        } else if (model.dense_27b) {
            session.attach_qwen27_dflash2(model.dflash2_model);
        } else {
            session.attach_flash_dflash2(model.dflash2_model);
        }
    });
}

extern "C" int vf_text_session_dflash2_set_expected_prompt_tokens(
    void* handle, uint32_t expected_tokens, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!handle) {
            throw std::invalid_argument("invalid DFlash2 session handle");
        }
        auto& session = *static_cast<vf::Session*>(handle);
        const int total = expected_tokens > 0 ? static_cast<int>(expected_tokens) : 0;
        if (session.flash_dflash2 && session.flash_dflash2->valid) {
            session.flash_dflash2->set_expected_prompt_tokens(total);
            return;
        }
        if (session.qwen27_dflash2 && session.qwen27_dflash2->valid) {
            session.qwen27_dflash2->set_expected_prompt_tokens(total);
            return;
        }
        if (session.inkling2_dflash2 && session.inkling2_dflash2->valid) {
            session.inkling2_dflash2->set_expected_prompt_tokens(total);
            return;
        }
        throw std::logic_error("DFlash2 session is not active");
    });
}

extern "C" int vf_text_session_dflash2_propose(
    void* handle, uint32_t anchor_token, int32_t position, const vf::sampling::Params* sample,
    bool* out_armed, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!handle || !sample) {
            throw std::invalid_argument("invalid DFlash2 propose arguments");
        }
        vf::validate_dflash2_sampling(*sample);
        auto& session = *static_cast<vf::Session*>(handle);
        vf::precision::Scope scope(vf::call_context(&session.model, vf::precision::exact,
                                                    vf::precision::Phase::decode, nullptr, 0));
        bool armed = false;
        if (session.model.inkling2) {
            if (sample->temperature > 0.0f) {
                throw std::invalid_argument("Inkling-2 DFlash2 supports greedy exact decoding only");
            }
            if (session.inkling2_dflash2 && session.inkling2_dflash2->valid) {
                armed = session.inkling2_dflash2->maybe_prepropose(
                    *session.model.inkling2, session.history_copy,
                    anchor_token, position, session.stop_ids);
            }
        } else if (session.model.dense_27b) {
            armed = vf::propose_qwen27_dflash2(session, anchor_token, position, *sample);
        } else {
            armed = vf::propose_flash_dflash2(session, anchor_token, position, *sample);
        }
        if (out_armed) {
            *out_armed = armed;
        }
    });
}

extern "C" int vf_text_session_dflash2_verify_step_constrained(
    void* handle, uint32_t tok0, int32_t position, uint32_t remaining_budget, uint32_t plan,
    const vf::sampling::Params* sample, const vf::GreedyGrammarOracle* grammar,
    uint32_t* out_tokens, size_t out_capacity,
    size_t* out_count, bool* out_next_armed, bool* out_stopped, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!handle || !sample || !out_tokens || !out_count || out_capacity == 0 || remaining_budget == 0) {
            throw std::invalid_argument("invalid DFlash2 verify step arguments");
        }
        const bool has_grammar = grammar != nullptr && static_cast<bool>(*grammar);
        vf::validate_dflash2_sampling(*sample, has_grammar);
        auto& session = *static_cast<vf::Session*>(handle);
        const bool flash_family = !session.model.dense_27b && !session.model.glm &&
            !session.model.inkling2 && !session.model.deepseek &&
            !session.model.bailing && !session.model.ernie55 && !session.model.nemochonk;
        const bool greedy_nax = (plan & ~vf::dflash2_nax_verify) == 0 && !(sample->temperature > 0.0f);
        const bool flash_greedy_qmv = flash_family && plan == vf::precision::c_verify_nax_qmv &&
            !(sample->temperature > 0.0f) && !has_grammar;
        const bool inkling2_greedy_sdpa = session.model.inkling2 &&
            (plan & ~(vf::precision::c_verify_nax_sdpa | vf::precision::k_inkling2_rot4_kv)) == vf::precision::exact &&
            !(sample->temperature > 0.0f) && !has_grammar;
        if (has_grammar && (plan & vf::precision::c_verify_nax_qmv) != 0) {
            throw std::invalid_argument("unsupported precision plan for constrained DFlash2 verification");
        }
        if (plan != vf::precision::exact &&
            !(session.model.dense_27b && (plan == vf::precision::c_qwen_dflash_qmm || greedy_nax)) &&
            !flash_greedy_qmv &&
            !inkling2_greedy_sdpa) {
            throw std::invalid_argument("unsupported precision plan for DFlash2 verification");
        }
        const int effective_budget = static_cast<int>(std::min<size_t>(remaining_budget, out_capacity));
        vf::precision::Scope scope(vf::call_context(&session.model, plan,
                                                    vf::precision::Phase::decode, nullptr, 0));
        std::vector<uint32_t> committed;
        bool next_armed = false;
        if (session.model.inkling2) {
            if (sample->temperature > 0.0f || has_grammar) {
                throw std::invalid_argument("Inkling-2 DFlash2 supports greedy exact decoding only");
            }
            if (!session.inkling2_dflash2 || !session.inkling2) {
                throw std::logic_error("Inkling-2 DFlash2 session is not active");
            }
            session.inkling2_dflash2->verify_step(
                *session.model.inkling2, *session.inkling2, session.history_copy,
                tok0, position, effective_budget, session.context_len,
                session.stop_ids, committed, &next_armed,
                static_cast<vf::precision::Plan>(plan));
        } else if (session.model.dense_27b) {
            vf::verify_qwen27_dflash2_step(session, tok0, position, effective_budget,
                                           committed, *sample, &next_armed, has_grammar ? grammar : nullptr);
        } else {
            vf::verify_flash_dflash2_step(session, tok0, position, effective_budget,
                                          committed, *sample, has_grammar ? grammar : nullptr);
            const int32_t next_pos = position + static_cast<int32_t>(committed.size());
            next_armed = session.flash_dflash2 && session.flash_dflash2->has_pending_draft(next_pos);
        }
        if (committed.size() > out_capacity) {
            throw std::runtime_error("DFlash2 verify output exceeds caller buffer");
        }
        std::copy(committed.begin(), committed.end(), out_tokens);
        *out_count = committed.size();
        if (out_next_armed) {
            *out_next_armed = next_armed;
        }
        if (out_stopped) {
            *out_stopped = !committed.empty() && session.stops(committed.back());
        }
    });
}

extern "C" int vf_text_session_dflash2_verify_step(
    void* handle, uint32_t tok0, int32_t position, uint32_t remaining_budget, uint32_t plan,
    const vf::sampling::Params* sample, uint32_t* out_tokens, size_t out_capacity,
    size_t* out_count, bool* out_next_armed, bool* out_stopped, char* error, size_t capacity) noexcept {
    return vf_text_session_dflash2_verify_step_constrained(
        handle, tok0, position, remaining_budget, plan, sample, nullptr,
        out_tokens, out_capacity, out_count, out_next_armed, out_stopped, error, capacity);
}

extern "C" int vf_text_dflash2_verify_qwen27_batch_constrained(
    const vf::DFlash2BatchLane* lanes, size_t count, uint32_t plan,
    const vf::GreedyGrammarOracle* grammars, vf::DFlash2BatchStep* steps,
    char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!lanes || !steps || count == 0 || count > vf::qwen27_pair_sdpa::max_lanes || !lanes[0].session) {
            throw std::invalid_argument("invalid Qwen27 DFlash2 batch arguments");
        }
        const auto* model = &lanes[0].session->model;
        if (plan != vf::precision::exact &&
            (!model->dense_27b ||
             (plan != vf::precision::c_qwen_dflash_qmm &&
              plan != vf::precision::c_verify_nax_sdpa &&
              plan != vf::precision::c_verify_nax_qmv &&
              plan != vf::dflash2_nax_verify))) {
            throw std::invalid_argument("unsupported precision plan for Qwen27 DFlash2 verification");
        }
        vf::precision::Scope scope(vf::call_context(model, plan,
                                                    vf::precision::Phase::decode, nullptr, 0));
        vf::verify_qwen27_dflash2_lanes({lanes, count}, {steps, count},
                                        grammars ? std::span<const vf::GreedyGrammarOracle>{grammars, count}
                                                 : std::span<const vf::GreedyGrammarOracle>{});
    });
}

extern "C" int vf_text_dflash2_verify_qwen27_batch(
    const vf::DFlash2BatchLane* lanes, size_t count, uint32_t plan, vf::DFlash2BatchStep* steps,
    char* error, size_t capacity) noexcept {
    return vf_text_dflash2_verify_qwen27_batch_constrained(lanes, count, plan, nullptr, steps, error, capacity);
}

extern "C" int vf_text_dflash2_verify_flash_batch(
    const vf::DFlash2BatchLane* lanes, size_t count, uint32_t plan, vf::DFlash2BatchStep* steps,
    char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!lanes || !steps || count == 0 || count > 4 || !lanes[0].session) {
            throw std::invalid_argument("invalid Flash DFlash2 batch arguments");
        }
        const auto* model = &lanes[0].session->model;
        const bool flash_family = !model->dense_27b && !model->glm && !model->inkling2 &&
            !model->deepseek && !model->bailing && !model->ernie55 && !model->nemochonk;
        const bool all_greedy = std::all_of(lanes, lanes + count, [](const vf::DFlash2BatchLane& lane) {
            return !(lane.sample.temperature > 0.0f);
        });
        if (plan != vf::precision::exact &&
            !(flash_family && plan == vf::precision::c_verify_nax_qmv && all_greedy)) {
            throw std::invalid_argument("unsupported precision plan for Flash DFlash2 verification");
        }
        vf::precision::Scope scope(vf::call_context(model, plan,
                                                    vf::precision::Phase::decode, nullptr, 0));
        vf::verify_flash_dflash2_lanes({lanes, count}, {steps, count});
    });
}

extern "C" int vf_text_dflash2_verify_inkling2_batch(
    const vf::DFlash2BatchLane* lanes, size_t count, uint32_t plan, vf::DFlash2BatchStep* steps,
    char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!lanes || !steps || count == 0 || count > 4 || !lanes[0].session) {
            throw std::invalid_argument("invalid Inkling2 DFlash2 batch arguments");
        }
        const auto* model = &lanes[0].session->model;
        const bool all_greedy = std::all_of(lanes, lanes + count, [](const vf::DFlash2BatchLane& lane) {
            return !(lane.sample.temperature > 0.0f);
        });
        if (plan != vf::precision::exact &&
            !(model->inkling2 &&
              (plan & ~(vf::precision::c_verify_nax_sdpa | vf::precision::k_inkling2_rot4_kv)) == vf::precision::exact &&
              all_greedy)) {
            throw std::invalid_argument("unsupported precision plan for Inkling2 DFlash2 verification");
        }
        vf::precision::Scope scope(vf::call_context(model, plan,
                                                    vf::precision::Phase::decode, nullptr, 0));
        vf::verify_inkling2_dflash2_lanes({lanes, count}, {steps, count});
    });
}

extern "C" void vf_text_session_dflash2_stats(const void* handle, uint64_t* out) noexcept {
    if (!handle || !out) {
        return;
    }
    const auto& session = *static_cast<const vf::Session*>(handle);
    std::fill_n(out, 5, 0);
    if (session.flash_dflash2) {
        const auto& s = session.flash_dflash2->stats;
        out[0] = s.verify_steps;
        out[1] = s.draft_tokens;
        out[2] = s.accepted;
        out[3] = s.committed;
        out[4] = s.sentinel_disabled_steps;
        return;
    }
    if (session.qwen27_dflash2) {
        const auto& s = session.qwen27_dflash2->stats;
        out[0] = s.verify_steps;
        out[1] = s.draft_tokens;
        out[2] = s.accepted;
        out[3] = s.committed;
        out[4] = s.sentinel_disabled_steps;
        return;
    }
    if (session.inkling2_dflash2) {
        const auto& s = session.inkling2_dflash2->stats;
        out[0] = s.verify_steps;
        out[1] = s.draft_tokens;
        out[2] = s.accepted;
        out[3] = s.committed;
        out[4] = s.sentinel_disabled_steps;
    }
}

extern "C" bool vf_text_model_has_dflash2(const void* handle) noexcept {
    if (!handle) {
        return false;
    }
    return static_cast<const vf::Model*>(handle)->dflash2_model != nullptr;
}

extern "C" bool vf_text_session_dflash2_active(const void* handle) noexcept {
    if (!handle) {
        return false;
    }
    const auto& session = *static_cast<const vf::Session*>(handle);
    return (session.flash_dflash2 && session.flash_dflash2->valid) ||
           (session.qwen27_dflash2 && session.qwen27_dflash2->valid) ||
           (session.inkling2_dflash2 && session.inkling2_dflash2->valid);
}

extern "C" bool vf_text_session_dflash2_has_draft(const void* handle, int32_t position) noexcept {
    if (!handle) {
        return false;
    }
    const auto& session = *static_cast<const vf::Session*>(handle);
    const bool flash_ready = session.flash_dflash2 &&
        session.flash_dflash2->has_pending_draft(position) &&
        (session.flash_dflash2->pending_from_copy
            ? (!session.flash_dflash2->sentinel.bypass && session.history_copy && vf::copy_draft_enabled())
            : session.flash_dflash2->sentinel.should_use_draft());
    const bool qwen27_ready = session.qwen27_dflash2 &&
        session.qwen27_dflash2->has_pending_draft(position) &&
        (!session.qwen27_dflash2->pending_from_copy ||
         (!session.qwen27_dflash2->sentinel.bypass && session.history_copy && vf::copy_draft_enabled()));
    return flash_ready ||
           qwen27_ready ||
           (session.inkling2_dflash2 && session.inkling2_dflash2->has_pending_draft(position));
}

// Flash MTP process totals: drafts, verify_steps, accepted, committed, folded_rows,
// draft_rows, checked_steps; decode QSA: top-k selector rows, FP32 index mirror builds,
// mirrored rows converted.
extern "C" void vf_flash_mtp_counts(uint64_t* out) noexcept {
    const auto& totals = vf::flash_mtp::totals;
    out[0] = totals.drafts;
    out[1] = totals.verify_steps;
    out[2] = totals.accepted;
    out[3] = totals.committed;
    out[4] = totals.folded_rows;
    out[5] = totals.draft_rows;
    out[6] = vf::flash_mtp::checked_steps;
    out[7] = vf::qsa_singleton::topk_rows;
    out[8] = vf::attention_detail::index_f32_builds;
    out[9] = vf::attention_detail::index_f32_rows_converted;
}

extern "C" void vf_batch_kernel_counts(uint64_t* out) noexcept {
    const auto& hc = vf::glm_hc_prefill::counts;
    out[0] = hc.calls;
    out[1] = hc.rows;
    out[2] = hc.normalize;
    out[3] = hc.collapse;
    out[4] = hc.expand;
    const auto& kda = vf::glm_kda_prefill::counts;
    out[5] = kda.launches;
    out[6] = kda.lanes;
    out[7] = kda.rows;
    out[8] = kda.merged_segments;
    out[9] = kda.fallback_lanes;
    const auto& fs = vf::glm53::fast_select_counts;
    out[10] = fs.probes;
    out[11] = fs.disabled;
    out[12] = fs.calls;
    const auto& epi = vf::flash_moe_epilogue::usage;
    out[13] = epi.probe_passed;
    out[14] = epi.route_map_calls;
    out[15] = epi.combine_calls;
    out[16] = epi.routed_rows;
}

extern "C" void vf_fused_kernel_counts(uint64_t* out) noexcept {
    const auto& hc = vf::glm_hc_decode::counts;
    out[0] = hc.sites;
    out[1] = hc.deferred;
    out[2] = hc.flushes;
    const auto& kda = vf::glm_kda_decode::counts;
    out[3] = kda.layers;
    const auto& moe = vf::glm_decode_moe::v2_counts;
    out[4] = moe.layers[1] + moe.layers[2] + moe.layers[3] + moe.layers[4];
    out[5] = moe.selected[1] + moe.selected[2] + moe.selected[3] + moe.selected[4];
    out[6] = vf::glm53::mla_hoisted_layers[2] + vf::glm53::mla_hoisted_layers[3] +
             vf::glm53::mla_hoisted_layers[4];
    out[7] = vf::qsa_singleton::pair_rows;
    out[8] = vf::ple_pair_gathers;
    out[9] = vf::verify_device_readouts;
    out[10] = vf::glm_hc_prefill::counts.stock_tree;
}

// Snapshot export at `length` tokens: one sink call per block end in `ends` (kind 0), then
// the anchor (kind 1) when asked. A sink that returns false stops the export.
extern "C" int vf_text_session_snapshot_export(
    void* handle, uint64_t length, const uint64_t* ends, size_t count, bool anchor,
    bool (*sink)(void* user, uint32_t kind, uint64_t end, const uint8_t* data, size_t size, uint32_t cells),
    void* user,
    char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!handle || !sink || (count && !ends)) {
            throw std::invalid_argument("invalid snapshot export arguments");
        }
        auto& session = *static_cast<vf::Session*>(handle);
        const auto write = [&](bool is_anchor, uint64_t end, std::span<const uint8_t> record, uint32_t cells) {
            return sink(user, is_anchor ? 1u : 0u, end, record.data(), record.size(), cells);
        };
        if (session.deepseek) {
            auto identity = session.model.deepseek_identity;
            if (session.model.deepseek->has_bos_sink_guard && session.deepseek->bos_sink_guard) {
                identity.config_digest ^= 0x424f5353494e4b31ULL;
            }
            vf::snapshot::export_deepseek(*session.deepseek, *session.model.deepseek,
                identity, length, {ends, count}, anchor, write);
        } else if (session.bailing) {
            vf::snapshot::export_bailing(*session.bailing, session.model.bailing_identity,
                length, {ends, count}, anchor, write);
        } else if (session.inkling2) {
            vf::snapshot::export_inkling2(*session.inkling2, session.model.inkling2_identity,
                length, {ends, count}, anchor, write);
        } else if (session.ernie55) {
            vf::snapshot::export_ernie55(*session.ernie55, session.model.ernie55_identity, length, {ends, count}, anchor, write);
        } else if (session.nemochonk) {
            vf::snapshot::export_nemochonk(*session.nemochonk, *session.model.nemochonk,
                session.model.nemochonk_identity, length, {ends, count}, anchor, write);
        } else {
            vf::snapshot::export_session(session, static_cast<int64_t>(length), {ends, count}, anchor, write);
        }
    });
}

struct SnapshotImporterHandle {
    vf::Session& session;
    uint64_t length;
    std::unique_ptr<vf::dsv41::SnapshotImporter> deepseek;
    std::unique_ptr<vf::bailing::SnapshotImporter> bailing;
    std::unique_ptr<vf::inkling2::SnapshotImporter> inkling2;
    std::unique_ptr<vf::snapshot::Importer<vf::Session>> regular;
    std::unique_ptr<vf::ernie55::SnapshotImporter> ernie55;
    std::unique_ptr<vf::nemochonk::SnapshotImporter> nemochonk;
};

// Begin an incremental snapshot import at `length` tokens from `anchor`. Callers then feed
// each 256-token block via `vf_text_session_snapshot_block` and finalize with
// `vf_text_session_snapshot_finish` (or clean up early with `vf_text_session_snapshot_abort`).
extern "C" int vf_text_session_snapshot_begin(
    void* handle, uint64_t length, const uint8_t* anchor, size_t anchor_size,
    int physical_pages, vf::qsa_paged::FaultCellsFn fault, void* context, void (*drop_context)(void*),
    void** out_importer, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        std::shared_ptr<void> owner;
        if (drop_context) owner = std::shared_ptr<void>(context, drop_context);
        if ((context && !drop_context) || bool(fault) != bool(owner) || (fault && physical_pages <= 0)) {
            throw std::invalid_argument("invalid snapshot paging arguments");
        }
        if (!handle || !anchor || !out_importer) {
            throw std::invalid_argument("invalid snapshot import arguments");
        }
        *out_importer = nullptr;
        auto& session = *static_cast<vf::Session*>(handle);
        if (session.active_snapshot_importer) {
            throw std::invalid_argument("another snapshot import is already active on this session");
        }
        auto importer = std::make_unique<SnapshotImporterHandle>(SnapshotImporterHandle{session, length, {}, {}, {}, {}, {}, {}});
        if (session.deepseek) {
            if (fault) throw std::invalid_argument("DeepSeek snapshots have no QSA cells");
            auto& state = *session.deepseek;
            if (state.active_turn || state.active_step || length > static_cast<uint64_t>(state.context_limit)) {
                throw std::invalid_argument("DeepSeek snapshot does not fit this session");
            }
            auto identity = session.model.deepseek_identity;
            if (session.model.deepseek->has_bos_sink_guard && session.deepseek->bos_sink_guard) {
                identity.config_digest ^= 0x424f5353494e4b31ULL;
            }
            importer->deepseek = std::make_unique<vf::dsv41::SnapshotImporter>(
                state, std::span<const uint8_t>{anchor, anchor_size},
                identity, static_cast<int>(length));
        } else if (session.bailing) {
            if (fault) throw std::invalid_argument("Bailing snapshots have no QSA cells");
            session.reset();
            if (length > static_cast<uint64_t>(session.context_len)) {
                throw std::invalid_argument("Bailing snapshot exceeds session context limit");
            }
            importer->bailing = std::make_unique<vf::bailing::SnapshotImporter>(
                *session.bailing, std::span<const uint8_t>{anchor, anchor_size},
                session.model.bailing_identity, static_cast<int>(length));
        } else if (session.inkling2) {
            if (fault) throw std::invalid_argument("Inkling2 snapshots have no QSA cells");
            session.reset();
            if (length > static_cast<uint64_t>(session.context_len)) {
                throw std::invalid_argument("Inkling2 snapshot exceeds session context limit");
            }
            importer->inkling2 = std::make_unique<vf::inkling2::SnapshotImporter>(
                *session.inkling2, std::span<const uint8_t>{anchor, anchor_size},
                session.model.inkling2_identity, static_cast<int>(length));
        } else if (session.ernie55) {
            session.reset();
            const uint64_t limit = session.context_len > 0 ? session.context_len : session.model.max_context;
            if (fault || length > limit) {
                throw std::invalid_argument("ERNIE 5.5 snapshot does not fit this session");
            }
            importer->ernie55 = std::make_unique<vf::ernie55::SnapshotImporter>(
                *session.ernie55, std::span<const uint8_t>{anchor, anchor_size},
                session.model.ernie55_identity, static_cast<int>(length));
        } else if (session.nemochonk) {
            if (fault) throw std::invalid_argument("NemoChonk snapshots have no QSA cells");
            const uint64_t limit = session.context_len > 0 ? session.context_len : session.model.max_context;
            if (length > limit) {
                throw std::invalid_argument("NemoChonk snapshot does not fit this session");
            }
            session.reset();
            importer->nemochonk = std::make_unique<vf::nemochonk::SnapshotImporter>(
                *session.nemochonk, *session.model.nemochonk,
                std::span<const uint8_t>{anchor, anchor_size},
                session.model.nemochonk_identity, static_cast<int>(length));
        } else {
            session.reset();
            const int limit = session.limit_snapshot_capacity ? session.context_len : 0;
            importer->regular = std::make_unique<vf::snapshot::Importer<vf::Session>>(
                session, static_cast<int64_t>(length), std::span<const uint8_t>{anchor, anchor_size},
                limit, vf::snapshot::Paging{fault, owner, physical_pages, 0});
        }
        void* raw = importer.release();
        session.active_snapshot_importer = raw;
        *out_importer = raw;
    });
}

extern "C" int vf_text_session_snapshot_block(
    void* importer_handle, size_t index, const uint8_t* bytes, size_t size,
    char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!importer_handle || (size && !bytes)) {
            throw std::invalid_argument("invalid snapshot block arguments");
        }
        auto& importer = *static_cast<SnapshotImporterHandle*>(importer_handle);
        if (importer.session.active_snapshot_importer != importer_handle) {
            throw std::invalid_argument("stale snapshot importer handle");
        }
        std::span<const uint8_t> record{bytes, size};
        if (importer.deepseek) {
            importer.deepseek->stage_block(index, record);
        } else if (importer.bailing) {
            importer.bailing->stage_block(index, record);
        } else if (importer.inkling2) {
            importer.inkling2->stage_block(index, record);
        } else if (importer.ernie55) {
            importer.ernie55->stage_block(index, record);
        } else if (importer.nemochonk) {
            importer.nemochonk->stage_block(index, record);
        } else {
            importer.regular->stage_block(index, record);
        }
    });
}

extern "C" int vf_text_session_snapshot_finish(
    void* importer_handle, const uint32_t* tokens, char* error, size_t capacity) noexcept {
    std::unique_ptr<SnapshotImporterHandle> importer(static_cast<SnapshotImporterHandle*>(importer_handle));
    return vf::call(error, capacity, [&] {
        if (!importer) {
            throw std::invalid_argument("invalid snapshot importer handle");
        }
        auto& session = importer->session;
        if (session.active_snapshot_importer != importer_handle) {
            throw std::invalid_argument("stale snapshot importer handle");
        }
        session.active_snapshot_importer = nullptr;
        const uint64_t length = importer->length;
        if (importer->deepseek) {
            importer->deepseek->finish();
            session.deepseek_copy_window = {};
            session.deepseek_dspark_budget = {};
            session.copy_streak_active = false;
            if (session.deepseek_copy) {
                if (tokens && length > 0) {
                    const size_t n = static_cast<size_t>(length);
                    const size_t cap = static_cast<size_t>(vf::flash_mtp::CopyHistory::window);
                    const size_t skip = n > cap ? n - cap : 0;
                    session.deepseek_copy->rebuild({tokens + skip, n - skip});
                } else {
                    session.deepseek_copy->reset();
                }
            }
            return;
        }
        if (importer->bailing) {
            try {
                importer->bailing->finish();
            } catch (...) {
                session.reset();
                throw;
            }
            session.restart_bailing_copy();
            if (session.bailing_copy && tokens && length > 0) {
                const size_t n = static_cast<size_t>(length);
                const size_t cap = static_cast<size_t>(vf::flash_mtp::CopyHistory::window);
                const size_t skip = n > cap ? n - cap : 0;
                session.bailing_copy->rebuild({tokens + skip, n - skip});
                session.bailing_copy_base = static_cast<int64_t>(session.bailing->position()) -
                    static_cast<int64_t>(n - skip);
            }
            return;
        }
        if (importer->nemochonk) {
            try {
                importer->nemochonk->finish();
            } catch (...) {
                importer->nemochonk.reset();
                session.reset();
                throw;
            }
            return;
        }
        if (importer->inkling2 || importer->ernie55) {
            try {
                if (importer->ernie55) importer->ernie55->finish();
                else importer->inkling2->finish();
                if (session.history_copy) {
                    session.history_copy->restore({tokens, tokens ? static_cast<size_t>(length) : 0},
                                                   static_cast<int64_t>(length));
                }
                if (importer->inkling2 && session.inkling2_dflash2) {
                    session.inkling2_dflash2->reset();
                    session.inkling2_dflash2->state.next_pos = session.inkling2->position();
                    session.inkling2->set_external_taps(session.inkling2_dflash2->tap_spec());
                }
            } catch (...) {
                session.reset();
                throw;
            }
            return;
        }
        try {
            importer->regular->finish();
            if (tokens && session.flash_mtp && session.flash_mtp->valid) {
                session.flash_mtp->copy.append({tokens, static_cast<size_t>(length)});
                if (session.model.flash_mtp->shortlist) {
                    session.flash_mtp->shortlist.prefill({tokens, static_cast<size_t>(length)}, 0);
                }
            }
            if (tokens && session.mtp && session.mtp->valid) {
                session.mtp->shortlist.prefill({tokens, static_cast<size_t>(length)}, 0);
            }
            if (session.flash_dflash2) {
                session.flash_dflash2->reset();
                session.flash_dflash2->state.next_pos = static_cast<int>(length);
                if (session.history_copy) {
                    session.history_copy->restore({tokens, tokens ? static_cast<size_t>(length) : 0},
                                                  static_cast<int64_t>(length));
                }
            }
            if (session.qwen27_dflash2) {
                session.qwen27_dflash2->reset();
                session.qwen27_dflash2->state.next_pos = static_cast<int>(length);
                if (session.history_copy) {
                    session.history_copy->restore({tokens, tokens ? static_cast<size_t>(length) : 0},
                                                  static_cast<int64_t>(length));
                }
            }
        } catch (...) {
            session.reset();
            throw;
        }
    });
}

extern "C" void vf_text_session_snapshot_abort(void* importer_handle) noexcept {
    if (!importer_handle) return;
    std::unique_ptr<SnapshotImporterHandle> importer(static_cast<SnapshotImporterHandle*>(importer_handle));
    auto& session = importer->session;
    if (session.active_snapshot_importer == importer_handle) {
        session.active_snapshot_importer = nullptr;
        if (!importer->deepseek && !importer->ernie55) {
            importer.reset();
            session.reset();
        }
    }
}

extern "C" int vf_text_session_enable_qsa_paging(
    void* handle, int physical_pages, vf::qsa_paged::FaultCellsFn fault, void* context,
    void (*drop_context)(void*), char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        std::shared_ptr<void> owner;
        if (drop_context) owner = std::shared_ptr<void>(context, drop_context);
        if (!handle || (context && !drop_context) || !fault || !owner || physical_pages <= 0) {
            throw std::invalid_argument("invalid QSA paging arguments");
        }
        auto& session = *static_cast<vf::Session*>(handle);
        if (session.active_snapshot_importer || session.savepoints.depth() > 0) {
            throw std::invalid_argument("cannot enable QSA paging on an active session");
        }
        if (session.deepseek || session.bailing || session.inkling2 || session.ernie55 || session.nemochonk) {
            throw std::invalid_argument("model does not support QSA paging");
        }
        auto layers = vf::snapshot::cold_layers(session);
        if (layers.empty()) {
            throw std::invalid_argument("session has no trunk QSA layers");
        }
        for (const auto* cache : layers) {
            if (cache->kv_length != 0 || cache->paged || cache->keys || cache->values) {
                throw std::invalid_argument("QSA paging requires an empty session");
            }
        }
        std::vector<std::shared_ptr<vf::qsa_paged::Pool>> pools;
        pools.reserve(layers.size());
        for (size_t i = 0; i < layers.size(); ++i) {
            pools.push_back(std::make_shared<vf::qsa_paged::Pool>(
                physical_pages, 0, static_cast<uint32_t>(i), fault, owner));
        }
        for (size_t i = 0; i < layers.size(); ++i) {
            layers[i]->paged = std::move(pools[i]);
        }
    });
}

extern "C" int vf_text_session_qsa_promote_cold(
    void* handle, uint64_t cold_tokens, char* error, size_t capacity) noexcept {
    return vf::call(error, capacity, [&] {
        if (!handle || cold_tokens == 0 || cold_tokens % vf::snapshot::block_tokens != 0 ||
            cold_tokens > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("invalid QSA cold promotion length");
        }
        auto& session = *static_cast<vf::Session*>(handle);
        auto layers = vf::snapshot::cold_layers(session);
        if (layers.empty()) {
            throw std::invalid_argument("session has no trunk QSA layers");
        }
        const int target_tokens = static_cast<int>(cold_tokens);
        if (session.savepoints.depth() > 0) {
            int min_savepoint_len = std::numeric_limits<int>::max();
            session.savepoints.for_each([&](const vf::SessionMark& mark) {
                for (size_t i = 0; i < mark.layers.size() && i < session.layers.size(); ++i) {
                    if (vf::snapshot::trunk_qsa(session, i)) {
                        min_savepoint_len = std::min(min_savepoint_len, mark.layers[i].attention.kv.length);
                    }
                }
            });
            if (target_tokens > min_savepoint_len) {
                throw std::invalid_argument("cannot promote QSA cold pages past an active savepoint");
            }
        }
        const int new_cold_pages = target_tokens / vf::qsa_paged::page_rows;
        for (const auto* cache : layers) {
            if (!cache->paged) {
                throw std::invalid_argument("QSA paging is not enabled on this session");
            }
            if (cache->kv_length < target_tokens) {
                throw std::invalid_argument("cannot promote QSA cold pages past written tokens");
            }
            cache->paged->validate_promote_cold(new_cold_pages);
        }
        for (auto* cache : layers) {
            cache->paged->promote_cold(new_cold_pages);
        }
    });
}

extern "C" void vf_text_session_qsa_paged_stats(const void* handle, VfQsaPagedStats* out_stats) noexcept {
    if (!out_stats) return;
    *out_stats = {};
    if (!handle) return;
    const auto& session = *static_cast<const vf::Session*>(handle);
    for (size_t i = 0; i < session.layers.size(); ++i) {
        if (!vf::snapshot::trunk_qsa(session, i)) continue;
        const auto& paged = session.layers[i].attention.paged;
        if (!paged) continue;
        const auto& s = paged->stats();
        out_stats->fault_calls += s.fault_calls;
        out_stats->fault_cells += s.fault_cells;
        out_stats->hit_pages += s.hit_pages;
        out_stats->evictions += s.evictions;
        out_stats->pool_grows += s.pool_grows;
        out_stats->promoted_pages += s.promoted_pages;
        out_stats->fault_ns += s.fault_ns;
        out_stats->slot_capacity += static_cast<uint64_t>(paged->slot_capacity());
        out_stats->allocated_bytes += static_cast<uint64_t>(paged->allocated_bytes());
        ++out_stats->paged_layers;
    }
}

extern "C" bool vf_qsa_fused_scorer_qualified() noexcept {
    try {
        namespace keys = vf::qsa_block_keys;
        if (!vf::qsa_singleton::selector_enabled() || !keys::enabled() || !keys::qualified() ||
            !keys::select_qualified(513)) {
            return false;
        }
        // Select rounds both the single-stage width and the merge width to powers of two.
        for (int blocks = 2048; blocks <= keys::decode_max_blocks; blocks *= 2) {
            if (!keys::select_qualified(blocks)) return false;
        }
        return true;
    } catch (...) {
        return false;
    }
}
