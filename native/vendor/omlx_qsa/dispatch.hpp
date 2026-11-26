// SPDX-License-Identifier: Apache-2.0
// Adapted from oMLX v0.8.4 (bc55984ab090682c2ea90876f5e64afe5cfd67a4).
// Original dispatch: omlx/custom_kernels/{sparse_index,attention}/csrc.
// Keep only the Flash-Next QSA primitives and locate the installed metallibs.
#pragma once

#include <cmath>
#include <dlfcn.h>
#include <filesystem>
#include <sstream>

#include <mlx/backend/common/utils.h>
#include <mlx/backend/metal/device.h>
#include <mlx/backend/metal/kernels/steel/gemm/params.h>
#include <mlx/backend/metal/utils.h>
#include <mlx/ops.h>
#include <mlx/primitives.h>
#include <mlx/utils.h>

namespace vf::omlx_qsa {
using namespace mlx::core;

inline const std::filesystem::path& kernel_root() {
  static const auto root = [] {
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(&default_device), &info)) {
      auto dir = std::filesystem::path(info.dli_fname).parent_path();
      while (!dir.empty()) {
        const auto candidate = dir / "omlx" / "custom_kernels";
        std::error_code error;
        if (std::filesystem::is_regular_file(
                candidate / "sparse_index" / "omlx_sparse_index_kernels.metallib", error) &&
            std::filesystem::is_regular_file(
                candidate / "attention" / "omlx_attention_kernels.metallib", error)) {
          return candidate;
        }
        const auto parent = dir.parent_path();
        if (parent == dir) {
          break;
        }
        dir = parent;
      }
    }
    return std::filesystem::path{};
  }();
  return root;
}

inline constexpr auto topk_kernel_name = "qwen4_qsa_fp32_topk_indices_topk512_t256";

inline std::string score_kernel_name(Dtype dtype) {
  return "qwen4_qsa_indexer_score_" + type_to_name(dtype) + "_bm64_bn64_bk16_wm2_wn2";
}

inline std::string attention_kernel_name(Dtype dtype, int key_tile, int dimension_tile) {
  return "qwen4_qsa_sparse_gqa_" + type_to_name(dtype) + "_bk" + std::to_string(key_tile) +
      "_dc" + std::to_string(dimension_tile) + "_gqa12_hp16_d256_wm2";
}

inline MTL::Library* indexer_library(metal::Device& device) {
  return device.get_library("omlx_sparse_index_kernels", (kernel_root() / "sparse_index").string());
}

inline MTL::Library* attention_library(metal::Device& device) {
  return device.get_library("omlx_attention_kernels", (kernel_root() / "attention").string());
}

inline bool kernels_available(Device gpu, Dtype index_dtype, Dtype attention_dtype, bool use_nax) {
  if (kernel_root().empty()) {
    return false;
  }
  try {
    auto& device = metal::device(gpu);
    auto* library = indexer_library(device);
    device.get_kernel(score_kernel_name(index_dtype), library);
    device.get_kernel(topk_kernel_name, library);
    if (!use_nax) {
      device.get_kernel(attention_kernel_name(attention_dtype, 64, 64), attention_library(device));
    }
    return true;
  } catch (const std::runtime_error&) {
    return false;
  }
}

struct DSATopKParams {
  int rows;
  int L;
  int K;
  int topk;
  bool causal_valid_prefix;
};

inline bool row_contiguous(const array& arr) {
  return arr.flags().row_contiguous && arr.strides(-1) == 1 &&
      arr.offset() == 0;
}

inline array ensure_row_contiguous(const array& arr, Stream stream) {
  return contiguous(arr, false, stream);
}

class QSAIndexerScoresPrimitive : public Primitive {
 public:
  QSAIndexerScoresPrimitive(
      Stream stream,
      int mask_ratio,
      int mask_q_offset)
      : Primitive(stream),
        mask_ratio_(mask_ratio),
        mask_q_offset_(mask_q_offset) {}

  static bool unsupported(const array& q, const array& k, Stream s) {
    if (s.device == Device::cpu || q.dtype() != k.dtype()) {
      return true;
    }
    if (q.dtype() != float16 && q.dtype() != bfloat16) {
      return true;
    }
    if (!row_contiguous(q) || !row_contiguous(k)) {
      return true;
    }
    if (q.ndim() != 4 || k.ndim() != 4) {
      return true;
    }
    // This is intentionally the production Qwen4-Exp geometry only. A stale
    // config or generalized caller must stay on qsa_fast's fp32 MLX path.
    return q.shape(0) != 1 || k.shape(0) != 1 || q.shape(1) != 4 ||
        k.shape(1) != 1 || q.shape(2) <= 0 || k.shape(2) <= 0 ||
        q.shape(3) != 128 || k.shape(3) != 128;
  }

  void eval_cpu(
      const std::vector<array>& /* inputs */,
      std::vector<array>& /* outputs */) override {
    throw std::runtime_error(
        "QSAIndexerScoresPrimitive has no CPU path.");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& out = outputs[0];
    const auto& q = inputs[0];
    const auto& k = inputs[1];

    out.set_data(allocator::malloc(out.nbytes()));

    constexpr int bm = 64;
    constexpr int bn = 64;
    constexpr int bk = 16;
    constexpr int wm = 2;
    constexpr int wn = 2;
    const int B = q.shape(0);
    const int H = q.shape(1);
    const int M = q.shape(2);
    const int N = k.shape(2);
    const int D = q.shape(3);
    const int tiles_m = (M + bm - 1) / bm;
    const int tiles_n = (N + bn - 1) / bn;

    mlx::steel::GEMMParams params{
        /* const int M = */ M,
        /* const int N = */ N,
        /* const int K = */ D,
        /* const int lda = */ D,
        /* const int ldb = */ D,
        /* const int ldd = */ N,
        /* const int tiles_n = */ tiles_n,
        /* const int tiles_m = */ tiles_m,
        /* const int64_t batch_stride_a = */ int64_t(H) * M * D,
        /* const int64_t batch_stride_b = */ int64_t(N) * D,
        /* const int64_t batch_stride_d = */ int64_t(M) * N,
        /* const int swizzle_log = */ 0,
        /* const int gemm_k_iterations_aligned = */ D / bk,
        /* const int batch_ndim = */ 1};

    auto kernel = d.get_kernel(score_kernel_name(q.dtype()), indexer_library(d));
    auto& encoder = metal::get_command_encoder(s);
    encoder.set_compute_pipeline_state(kernel);
    encoder.set_input_array(q, 0);
    encoder.set_input_array(k, 1);
    encoder.set_output_array(out, 2);
    encoder.set_bytes(params, 3);
    encoder.set_bytes(mask_ratio_, 4);
    encoder.set_bytes(mask_q_offset_, 5);
    const float score_divisor = std::sqrt(static_cast<float>(D));
    encoder.set_bytes(score_divisor, 6);
    encoder.dispatch_threadgroups(
        MTL::Size(tiles_n, tiles_m, B),
        MTL::Size(wm * wn * 32, 1, 1));
  }

  DEFINE_NAME(OMLXQSAIndexerScores)
  DEFINE_INPUT_OUTPUT_SHAPE()
  bool is_equivalent(const Primitive& other) const override {
    const auto& rhs =
        static_cast<const QSAIndexerScoresPrimitive&>(other);
    return mask_ratio_ == rhs.mask_ratio_ &&
        mask_q_offset_ == rhs.mask_q_offset_;
  }
  auto state() const {
    return std::make_tuple(mask_ratio_, mask_q_offset_);
  }

 private:
  int mask_ratio_;
  int mask_q_offset_;
};

class QSAFP32TopKIndicesPrimitive : public Primitive {
 public:
  explicit QSAFP32TopKIndicesPrimitive(Stream stream)
      : Primitive(stream) {}

  void eval_cpu(
      const std::vector<array>& /* inputs */,
      std::vector<array>& /* outputs */) override {
    throw std::runtime_error("Qwen4 QSA FP32 top-k has no CPU path.");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    const auto& scores = inputs[0];
    auto& out = outputs[0];
    out.set_data(allocator::malloc(out.nbytes()));

    constexpr int topk = 512;
    constexpr int threads = 256;
    const int rows = scores.shape(1);
    DSATopKParams params{
        /* int rows = */ rows,
        /* int L = */ rows,
        /* int K = */ scores.shape(2),
        /* int topk = */ topk,
        /* bool causal_valid_prefix = */ false};

    auto kernel = d.get_kernel(topk_kernel_name, indexer_library(d));
    auto& encoder = metal::get_command_encoder(s);
    encoder.set_compute_pipeline_state(kernel);
    encoder.set_input_array(scores, 0);
    encoder.set_output_array(out, 1);
    encoder.set_bytes(params, 2);
    encoder.dispatch_threadgroups(
        MTL::Size(rows, 1, 1), MTL::Size(threads, 1, 1));
  }

  DEFINE_NAME(OMLXQSAFP32TopKIndices)
  DEFINE_INPUT_OUTPUT_SHAPE()
  bool is_equivalent(const Primitive& /* other */) const override {
    return true;
  }
  auto state() const {
    return std::make_tuple(nullptr);
  }
};


inline array qsa_indexer_scores(
    const array& queries,
    const array& pooled_keys,
    int mask_ratio,
    int mask_q_offset,
    StreamOrDevice s) {
  if (queries.ndim() != 4 || pooled_keys.ndim() != 4) {
    std::ostringstream msg;
    msg << "[sparse_index.qsa_indexer_scores] expected q/k rank "
        << "4, got " << queries.shape() << " and " << pooled_keys.shape()
        << ".";
    throw std::invalid_argument(msg.str());
  }
  if (queries.dtype() != pooled_keys.dtype() ||
      (queries.dtype() != float16 && queries.dtype() != bfloat16)) {
    throw std::invalid_argument(
        "[sparse_index.qsa_indexer_scores] q/k must have matching "
        "float16 or bfloat16 dtype.");
  }
  if (mask_ratio != 4 || mask_q_offset < 0) {
    std::ostringstream msg;
    msg << "[sparse_index.qsa_indexer_scores] requires "
        << "mask_ratio=4 and a non-negative mask_q_offset, got "
        << mask_ratio << " and " << mask_q_offset << ".";
    throw std::invalid_argument(msg.str());
  }

  auto stream = to_stream(s);
  auto q = ensure_row_contiguous(queries, stream);
  auto k = ensure_row_contiguous(pooled_keys, stream);
  if (QSAIndexerScoresPrimitive::unsupported(q, k, stream)) {
    std::ostringstream msg;
    msg << "[sparse_index.qsa_indexer_scores] unsupported shape "
        << "or layout; expected q [1,4,M,128] and k [1,1,N,128], got "
        << q.shape() << " and " << k.shape() << ".";
    throw std::invalid_argument(msg.str());
  }

  Shape out_shape{1, q.shape(2), k.shape(2)};
  return array(
      std::move(out_shape),
      float32,
      std::make_shared<QSAIndexerScoresPrimitive>(
          stream, mask_ratio, mask_q_offset),
      std::vector<array>{q, k});
}


inline array qsa_topk_indices(
    const array& scores,
    int topk,
    StreamOrDevice s) {
  if (scores.ndim() != 3 || scores.shape(0) != 1 ||
      scores.shape(1) < 1 || scores.dtype() != float32 || topk != 512 ||
      scores.shape(2) < topk) {
    std::ostringstream msg;
    msg << "[sparse_index.qsa_topk_indices] expected FP32 "
        << "scores [1, M>=1, N>=512] and topk=512, got " << scores.shape()
        << ", topk=" << topk << ".";
    throw std::invalid_argument(msg.str());
  }
  auto stream = to_stream(s);
  if (stream.device == Device::cpu) {
    throw std::invalid_argument("Qwen4 QSA FP32 top-k requires Metal.");
  }
  auto contiguous_scores = ensure_row_contiguous(scores, stream);
  Shape out_shape{1, contiguous_scores.shape(1), topk};
  return array(
      std::move(out_shape),
      uint32,
      std::make_shared<QSAFP32TopKIndicesPrimitive>(stream),
      std::vector<array>{contiguous_scores});
}

inline bool last_dim_contiguous(const array &arr) { return arr.strides(-1) == 1; }

struct Qwen4QSASparseGQAParams {
  int B;
  int q_heads;
  int kv_heads;
  int qL;
  int kL;
  int topk;
  int gqa_factor;
  int q_offset;

  float scale;

  int64_t Q_strides[3];
  int64_t K_strides[3];
  int64_t V_strides[3];
  int64_t Topk_strides[3];
  int64_t O_strides[3];
};

class SparseGQAAttentionPrimitive : public Primitive {
public:
  SparseGQAAttentionPrimitive(Stream stream, float scale, int q_offset,
                             int key_tile, int dimension_tile)
      : Primitive(stream), scale_(scale), q_offset_(q_offset),
        key_tile_(key_tile), dimension_tile_(dimension_tile) {}

  static bool unsupported(const array &q, const array &k, const array &v,
                          const array &selected, int q_offset, int key_tile,
                          int dimension_tile, Stream stream) {
    if (stream.device == Device::cpu || q.dtype() != k.dtype() ||
        q.dtype() != v.dtype()) {
      return true;
    }
    if (q.dtype() != float16 && q.dtype() != bfloat16) {
      return true;
    }
    if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 ||
        selected.ndim() != 4 || selected.dtype() != uint32) {
      return true;
    }
    if (!last_dim_contiguous(q) || !last_dim_contiguous(k) ||
        !last_dim_contiguous(v) || !last_dim_contiguous(selected)) {
      return true;
    }
    if (q.shape(0) != 1 || k.shape(0) != 1 || v.shape(0) != 1 ||
        selected.shape(0) != 1 || q.shape(1) != 24 || k.shape(1) != 2 ||
        v.shape(1) != 2 || q.shape(3) != 256 || k.shape(3) != 256 ||
        v.shape(3) != 256 || k.shape(2) != v.shape(2) || q.shape(2) <= 0 ||
        selected.shape(1) != 1 || selected.shape(2) != q.shape(2) ||
        selected.shape(3) != 512) {
      return true;
    }
    if (q_offset < 0 || q_offset + q.shape(2) > k.shape(2) ||
        !((dimension_tile == 32 && (key_tile == 128 || key_tile == 256)) ||
          (dimension_tile == 64 && (key_tile == 64 || key_tile == 128)))) {
      return true;
    }
    return false;
  }

  void eval_cpu(const std::vector<array> & /* inputs */,
                std::vector<array> & /* outputs */) override {
    throw std::runtime_error("SparseGQAAttentionPrimitive has no CPU path.");
  }

  void eval_gpu(const std::vector<array> &inputs,
                std::vector<array> &outputs) override {
    auto &stream = this->stream();
    auto &device = metal::device(stream.device);
    const auto &q = inputs[0];
    const auto &k = inputs[1];
    const auto &v = inputs[2];
    const auto &selected = inputs[3];
    auto &out = outputs[0];

    constexpr int gqa = 12;
    constexpr int wm = 2;

    out.set_data(allocator::malloc(out.nbytes()));
    Qwen4QSASparseGQAParams params{
        /* int B = */ 1,
        /* int q_heads = */ 24,
        /* int kv_heads = */ 2,
        /* int qL = */ q.shape(2),
        /* int kL = */ k.shape(2),
        /* int topk = */ selected.shape(3),
        /* int gqa_factor = */ gqa,
        /* int q_offset = */ q_offset_,
        /* float scale = */ scale_,
        /* int64_t Q_strides[3] = */ {q.strides(0), q.strides(1), q.strides(2)},
        /* int64_t K_strides[3] = */ {k.strides(0), k.strides(1), k.strides(2)},
        /* int64_t V_strides[3] = */ {v.strides(0), v.strides(1), v.strides(2)},
        /* int64_t Topk_strides[3] = */
        {selected.strides(0), selected.strides(1), selected.strides(2)},
        /* int64_t O_strides[3] = */
        {out.strides(0), out.strides(1), out.strides(2)}};

    auto kernel = device.get_kernel(attention_kernel_name(q.dtype(), key_tile_, dimension_tile_),
                                    attention_library(device));
    auto &encoder = metal::get_command_encoder(stream);
    encoder.set_compute_pipeline_state(kernel);
    encoder.set_input_array(q, 0);
    encoder.set_input_array(k, 1);
    encoder.set_input_array(v, 2);
    encoder.set_input_array(selected, 3);
    encoder.set_output_array(out, 4);
    encoder.set_bytes(params, 5);
    encoder.dispatch_threadgroups(MTL::Size(q.shape(2), k.shape(1), 1),
                                  MTL::Size(32, wm, 1));
  }

  DEFINE_NAME(OMLXSparseGQAAttention)
  DEFINE_INPUT_OUTPUT_SHAPE()
  bool is_equivalent(const Primitive &other) const override {
    const auto &rhs = static_cast<const SparseGQAAttentionPrimitive &>(other);
    return scale_ == rhs.scale_ && q_offset_ == rhs.q_offset_ &&
           key_tile_ == rhs.key_tile_ && dimension_tile_ == rhs.dimension_tile_;
  }
  auto state() const {
    return std::make_tuple(nullptr, scale_, q_offset_, key_tile_,
                           dimension_tile_);
  }

private:
  float scale_;
  int q_offset_;
  int key_tile_;
  int dimension_tile_;
};


inline array sparse_gqa_attention(const array &queries, const array &keys,
                                     const array &values,
                                     const array &selected_blocks, float scale,
                                     int q_offset, int key_tile,
                                     int dimension_tile, StreamOrDevice s) {
  auto stream = to_stream(s);
  if (SparseGQAAttentionPrimitive::unsupported(
          queries, keys, values, selected_blocks, q_offset, key_tile,
          dimension_tile, stream)) {
    std::ostringstream msg;
    msg << "[attention.sparse_gqa_attention] expected "
        << "q=[1,24,M,256], k/v=[1,2,K,256], uint32 selected blocks="
        << "[1,1,M,512], q_offset>=0, (BK,DC) in "
        << "{(128,32),(256,32),(64,64),(128,64)}; got " << queries.shape()
        << ", " << keys.shape() << ", " << values.shape() << ", "
        << selected_blocks.shape() << ".";
    throw std::invalid_argument(msg.str());
  }

  Shape out_shape{queries.shape(0), queries.shape(1), queries.shape(2),
                  queries.shape(3)};
  return array(std::move(out_shape), queries.dtype(),
               std::make_shared<SparseGQAAttentionPrimitive>(
                   stream, scale, q_offset, key_tile, dimension_tile),
               std::vector<array>{queries, keys, values, selected_blocks});
}

} // namespace vf::omlx_qsa
