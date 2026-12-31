#pragma once

// Layer by layer teacher forward of DeepSeek-V4.1 for calibration.
//
// forward_prefill_cohort runs every layer over one chunk before the next chunk. Calibration
// needs the opposite order: one layer over every chunk of every window, so only one layer's
// weights are resident and its Hessians collect over all calibration tokens before the next
// layer runs. The order changes nothing when each chunk carries the state that crosses
// layers, which is all of it:
//
//   * `h` [L, hc_mult, hidden] BF16 and `pre_mix` [L, hc_mult] FP32: the learned pre_mix of
//     the last layer feeds the next layer and the readout, never an identity mix.
//   * The compressed KV pools of the owner layers: a pool is written by its owner layer only,
//     and every later layer reads rows [0, (start + length) / ratio) of it, so a pool that
//     already holds the window's later chunks gives the same result.
//   * The indexer top-k and the candidate mask of the chunk (`LaneSharedAttn`), which index
//     sources and the candidate source layer pass on to later layers.
//   * Engram inputs, which depend on the chunk's tokens and the three tokens before it only.
//
// The SWA ring of a layer stays inside the layer pass: each window starts empty and the
// chunks of the window run in order. `CalibWindowState` holds the rest and writes to and
// reads from a deterministic binary file, so a calibration run can keep one window state
// per layer step on disk.
//
// One layer of the calibrated 2/3-bit recipe runs in three passes over the windows:
//
//   A  for each group of experts, the routed inputs of every training window add up into
//      FP32 Gram matrices, and the GPTQ solver turns the group into 2-bit and 3-bit gate and
//      up projections and a 3-bit down projection
//   B  every window advances by the layer. On the evaluation windows the MoE output of the
//      2-bit and the 3-bit candidates is compared with the teacher's. The difference of the
//      two errors ranks the layers that keep 3-bit gate and up projections.
//   R  after the last layer, the teacher's top 128 log probabilities of the evaluation rows
//      are kept for the student check.

#include "deepseek41.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace vf::dsv41::calib {

struct ChunkState {
    int start = 0;
    int length = 0;
    Array h{0.0f};
    Array pre_mix{0.0f};
    LaneSharedAttn shared;
};

// The rows of one owner's compressed KV pool.
struct PoolRows {
    int rows = 0;
    std::vector<uint8_t> main;
    std::vector<uint8_t> index;
};

struct CalibWindowState {
    // The first layer that has not run.
    int next_layer = 0;
    std::vector<int32_t> tokens;
    std::vector<ChunkState> chunks;
    // One entry per kv_source owner, empty until the owner layer runs.
    std::vector<PoolRows> pools;
};

// The embedded window split into chunks of `chunk_rows`, before layer 0. Needs the embedding.
CalibWindowState begin_window(const Model& model, std::span<const int32_t> tokens, int chunk_rows);

// Engram inputs of one chunk (the batch input a prefill of that chunk receives).
using EngramForChunk = std::function<const EngramBatchInput*(size_t chunk)>;
// A tap for one chunk, or null.
using TapForChunk = std::function<HessianTap*(size_t chunk)>;

// Run `layer` over every chunk of the window. `model` needs that layer's tensors only. A
// layer that reads Engram throws std::invalid_argument without Engram inputs for a chunk.
void run_layer(const Model& model, int layer, CalibWindowState& state, const EngramForChunk& engram,
               vf::precision::Plan plan, const TapForChunk& tap = {});

// Logits of every row after the last layer, one [length, vocab] FP32 array per chunk.
// Needs the final norm and the head.
std::vector<Array> readout(const Model& model, const CalibWindowState& state);

// Write `path` through `path.part` with F_NOCACHE, F_FULLFSYNC and a rename, then sync the
// directory, so a crash leaves the old file or the new one.
void write_window(const CalibWindowState& state, const std::string& path);
// Every count and size in the file is checked against the file size before it is used.
CalibWindowState read_window(const std::string& path);

// A model that holds only the tensors whose names start with one of `prefixes`, with the
// settings of `source` and the attention output policy of `layer` (pass -1 for none).
// Unloading a layer is dropping this model after `mx::synchronize()`.
Model subset(const Model& source, const std::vector<std::string>& prefixes, int layer);

// Per expert Gram matrices of a tap: H_in = X_e^T X_e over the tokens routed to expert e
// and H_mid = Y_e^T Y_e over the weighted activations of those routes, in FP32.
struct ExpertGrams {
    std::vector<Array> h_in;   // [hidden, hidden] per expert
    std::vector<Array> h_mid;  // [inter, inter] per expert
    std::vector<int64_t> samples;
};
ExpertGrams expert_grams(const HessianTap& tap, int experts);

// FP32 Gram matrices of experts [first, first + count), summed over the taps added so far.
struct GramGroup {
    int first = 0;
    int count = 0;
    Array h_in{0.0f};   // [count, hidden, hidden]
    Array h_mid{0.0f};  // [count, inter, inter]
    std::vector<int64_t> samples;
};
GramGroup gram_group(const Config& cfg, int first, int count);
// Add the routes of one tapped chunk to the experts of `group`.
void accumulate(GramGroup& group, const HessianTap& tap);
// Pass A of `layer` over the chunks of a window. The window is unchanged.
void gram_pass(const Model& model, int layer, CalibWindowState& state, const EngramForChunk& engram,
               vf::precision::Plan plan, GramGroup& group);

// GPTQ codes of one layer's routed experts, group after group, in expert order. Tensor names
// are `<variant>/<projection>.<weight|scales|biases>`: `gu2/w1` and `gu2/w3` (2 bits),
// `gu3/w1` and `gu3/w3` (3 bits) and `base/w2` (3 bits), MLX affine in groups of 64.
struct LayerQuant {
    std::map<std::string, std::vector<Array>> parts;
    std::map<std::string, Array> tensors;  // after `finish`
    // Experts by solver path (GPTQ, damped, round to nearest), gate/up then down.
    std::array<int64_t, 6> paths{};
    // The input rotation of the layer's routed experts, or null. Rotated codes quantize
    // W R against R^T H R, and the candidates run the rotated forward.
    std::shared_ptr<const oqh::Topology> oqh;
};
// Rotate the routed experts of `layer` in `out`: gate and up share `gu_words` in blocks of
// `gu_block`, down takes `down_words` in blocks of `down_block`.
void set_layer_oqh(const Model& model, int layer, LayerQuant& out, int gu_block, std::span<const uint32_t> gu_words,
                   int down_block, std::span<const uint32_t> down_words);
// R^T H R of row-major [n, d, d] Gram matrices H for the input rotation R of `mask`: the
// rotation acts on rows (H R), the transpose gives R^T H, and the rotation again gives R^T H R.
Array rotate_gram(const Array& h, const oqh::Mask& mask);
// Quantize the experts of `group` from the teacher bank of `layer`. The CPU factors batch
// k + 1 while the GPU sweeps batch k.
void solve_group(const Model& model, int layer, const GramGroup& group, LayerQuant& out, int batch);
void finish(LayerQuant& quant);

// Squared MoE output errors of both candidates against the teacher, summed.
struct DeltaSums {
    double gu2 = 0;
    double gu3 = 0;
    int64_t values = 0;
};
// Pass B: run `layer` over the window. With `delta`, also compare the candidates of `quant`
// on every chunk.
void advance(const Model& model, int layer, CalibWindowState& state, const EngramForChunk& engram,
             vf::precision::Plan plan, const LayerQuant* quant, DeltaSums* delta);

// One teacher row of the evaluation readout: the top 128 token ids, their log
// probabilities, the probability of the other tokens and their sum of p log p.
inline constexpr int kTopTokens = 128;
inline constexpr size_t kTopRecordBytes = kTopTokens * 8 + 8;
std::vector<uint8_t> top_records(const Model& model, const CalibWindowState& state);
void write_top_records(std::span<const uint8_t> records, const std::string& path);

// Student scores against the teacher records of the same rows.
//   bucket: KL over the 128 teacher tokens and one bucket for the rest, a lower bound of
//           the full KL divergence
//   upper:  the same terms with the rest bounded by the student's smallest tail log
//           probability, an upper bound of the full KL divergence
struct StudentScores {
    double bucket = 0;
    double upper = 0;
    int64_t top1 = 0;  // rows whose argmax matches
    int64_t top5 = 0;  // teacher top 5 tokens found in the student top 5
    int64_t rows = 0;
};
void score(const Model& model, const CalibWindowState& state, std::span<const uint8_t> teacher, StudentScores& out);
// The same for FP32 student log probabilities [rows, vocab] and the teacher records of
// those rows.
void score_log_probs(const Array& logq, std::span<const uint8_t> teacher, StudentScores& out);

}  // namespace vf::dsv41::calib
