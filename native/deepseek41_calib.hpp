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

#include "deepseek41.hpp"

#include <array>
#include <cstdint>
#include <functional>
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

// Run `layer` over every chunk of the window. `model` needs that layer's tensors only.
void run_layer(const Model& model, int layer, CalibWindowState& state, const EngramForChunk& engram,
               vf::precision::Plan plan, const TapForChunk& tap = {});

// Logits of every row after the last layer, one [length, vocab] FP32 array per chunk.
// Needs the final norm and the head.
std::vector<Array> readout(const Model& model, const CalibWindowState& state);

void write_window(const CalibWindowState& state, const std::string& path);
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

}  // namespace vf::dsv41::calib
