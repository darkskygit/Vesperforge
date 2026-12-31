#pragma once

#include "glm_mmap_embed.hpp"

#include "ernie55_attn.hpp"
#include "ernie55_blocks.hpp"
#include "ernie55_dspark.hpp"
#include "precision.hpp"

#include <algorithm>
#include <map>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace vf::ernie55 {

struct Ernie55BlockWeights {
    MhcWeights attention_mix;
    MhcWeights mlp_mix;
    Array attention_norm{0.0f};
    Array mlp_norm{0.0f};
    std::variant<Ernie55HcaWeights, Ernie55MlaDsaWeights> attention;
    std::variant<DenseSituMlpWeights, LatentMoeWeights> mlp;
};

struct Ernie55Model {
    explicit Ernie55Model(Ernie55Config config, bool with_dspark = false);
    bool try_load_packed_lm_head(int fd, uint64_t byte_offset);
    void load_tensor(std::string name, Array tensor);
    void load_expert_bank(int layer, int projection, const Array& packed, const Array& scales,
                          bool draft = false);
    void finish_weights();
    size_t weight_bytes() const { return loaded_bytes_; }

    Ernie55Config config;
    std::vector<Ernie55AttnConfig> attention_configs;
    std::vector<Ernie55BlockWeights> layers;
    size_t evict_embedding();
    glm_mmap_embed::Source streamed_embed, streamed_embed_standby;
    Array embed_tokens{0.0f};
    MhcContractWeights contract;
    Array norm{0.0f};
    LmHead lm_head;
    MultiMaxWeights multimax;
    std::optional<Ernie55DsparkWeights> dspark;

private:
    void check_lm_head_unloaded() const;
    std::map<std::string, Array, std::less<>> tensors_;
    size_t loaded_bytes_ = 0;
};

using AttentionState = std::variant<Ernie55HcaState, Ernie55MlaDsaState>;
using AttentionMark = std::variant<Ernie55HcaMark, Ernie55MlaDsaMark>;

struct Ernie55Capture {
    int start;
    Array rows;
};

struct Ernie55Mark {
    int position;
    std::vector<AttentionMark> layers;
    std::optional<Ernie55Capture> capture;
    std::optional<Ernie55DsparkMark> dspark;
};

struct Ernie55Session {
    explicit Ernie55Session(const Ernie55Model& model, bool capture_targets = false);
    int position() const { return position_; }
    bool dspark_ready() const;
    void reset();
    Ernie55Mark capture_mark() const;
    void restore_mark(const Ernie55Mark& mark);
    // Rewind a speculative suffix within the HCA ring's rollback slack.
    void truncate(int new_length);
    void collect_roots(std::vector<Array>& roots) const;

    const Ernie55Model& model;
    bool capture_targets;
    std::vector<AttentionState> layers;
    std::optional<Ernie55Capture> capture;
    std::optional<Ernie55DsparkState> dspark_state;
    int position_ = 0;
};

struct PrefillLane {
    Ernie55Session* session;
    std::span<const int32_t> tokens;
    bool want_readout = true;
};

Array forward_prefill(const Ernie55Model& model, Ernie55Session& session,
                      std::span<const int32_t> tokens, precision::Plan plan = precision::exact,
                      bool full_logits = false, bool exact_prefill = false,
                      bool want_readout = true);
Array forward_prefill_cohort(const Ernie55Model& model, std::span<const PrefillLane> lanes,
                             precision::Plan plan = precision::exact, bool full_logits = false,
                             bool exact_prefill = false);
Array forward_decode_batch(const Ernie55Model& model, std::span<Ernie55Session* const> sessions,
                           std::span<const int32_t> tokens, precision::Plan plan = precision::exact,
                           bool draft_exact_lanes = true);

// Drafts one lane can copy from its history. The FP8 projections read each weight once for up to
// eight rows, and a cohort of nine to 15 rows costs over three times a step without drafts.
inline constexpr int ernie55_copy_cap(int active_lanes) noexcept {
    return 8 / std::max(1, active_lanes) - 1;
}

struct VerifyLane {
    Ernie55Session* session;
    std::span<const int32_t> tokens;  // The current token and its drafts.
    std::span<const uint32_t> stop_ids = {};
};

// Verify the drafts of one to four sessions in one trunk pass and keep each accepted prefix.
std::vector<DsparkVerifyResult> forward_dspark_verify(const Ernie55Model& model,
                                                      std::span<const VerifyLane> lanes,
                                                      precision::Plan plan = precision::exact,
                                                      bool draft_exact_lanes = true);

}  // namespace vf::ernie55
