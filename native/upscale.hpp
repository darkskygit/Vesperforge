#pragma once

// Native Apple MLX / Metal super-resolution: Real-ESRGAN (RRDBNet,
// SRVGGNetCompact) and Real-CUGAN (UpCunet 2x/3x/4x, standard and Pro), with
// exact seam-free tiling, plus the GPU image frame used by the image pipeline.

#include <cstddef>
#include <cstdint>

#include <mlx/mlx.h>

#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace vf::upscale {
namespace mx = mlx::core;
using Array = mx::array;

enum class Arch : int32_t { rrdb = 0, compact = 1, cugan = 2 };

struct ModelDesc {
    Arch arch = Arch::rrdb;
    int32_t scale = 4;      // network output scale per axis
    int32_t blocks = 23;    // RRDB blocks / Compact intermediate convs
    int32_t features = 64;  // RRDB nf / Compact nf
    int32_t growth = 32;    // RRDB gc
    int32_t unshuffle = 1;  // RRDB pixel-unshuffle factor (2 for x2plus)
    bool pro = false;       // Real-CUGAN Pro input/output mapping
};

struct Model {
    ModelDesc desc;
    mx::Dtype dtype = mx::float16;
    // Convolutions in MLX OHWI layout at execution dtype; biases [O];
    // PReLU slopes [C]; SE 1x1 weights as FP32 matrices [O, I].
    std::unordered_map<std::string, Array> w;

    const Array& get(const std::string& name) const;
};

struct TensorView {
    std::string name;
    std::vector<int64_t> shape;  // PyTorch storage order
    const float* data;
};

// Builds a model from PyTorch-layout FP32 tensors with canonical names
// (see src/upscale/{esrgan,cugan}.rs). Validates every expected key and shape.
Model load(const ModelDesc& desc, const std::vector<TensorView>& tensors, mx::Dtype dtype);

enum class Tiling : int32_t {
    // Single pass over the whole image (reference).
    whole = 0,
    // Seam-free tiling that is mathematically identical to `whole`:
    // ESRGAN syncs per RRDB block with exact receptive-field halos,
    // CUGAN uses four global non-overlapping SE statistics barriers.
    exact = 1,
    // Official-style independent tiles with a fixed halo (approximate for
    // halos below the receptive field; CUGAN keeps global SE statistics).
    halo = 2,
};

struct RunOptions {
    Tiling tiling = Tiling::exact;
    int32_t tile = 512;  // core tile size in input pixels
    int32_t halo = 16;   // only for Tiling::halo
    bool clamp = true;   // clamp output to [0, 1]
};

struct RunStats {
    int64_t tiles = 0;        // tile evaluations (including SE barrier passes)
    int64_t yields = 0;       // yield callback invocations
    int64_t se_barriers = 0;  // CUGAN global statistics barriers completed
    int64_t halo = 0;         // effective halo in input pixels
};

using Yield = std::function<void()>;

// image: [H, W, 3] float in [0, 1]. Returns [s*H, s*W, 3] float32.
Array run(const Model& model, const Array& image, const RunOptions& options, const Yield& yield,
          RunStats* stats = nullptr);

// Receptive-field radius (input pixels) that makes one-shot halo tiling exact.
int exact_halo(const ModelDesc& desc);

// Layout helpers exposed for parity tests.
Array conv_transpose_torch(const Array& x, const Array& w_ohwi, int stride, int pad);
Array pixel_shuffle(const Array& x, int r);
Array pixel_unshuffle(const Array& x, int r);
Array reflect_pad(const Array& x, int top, int left, int bottom, int right);
Array resize_bilinear(const Array& x, int out_h, int out_w);

struct UpscaleFusedHitCounts {
    uint64_t nearest2x = 0;
    uint64_t bias_lrelu = 0;
    uint64_t bias_scaled_residual = 0;
};

UpscaleFusedHitCounts upscale_fused_hit_counts() noexcept;
void reset_upscale_fused_hit_counts() noexcept;

// Fused 0-ULP GPU helpers (fall back to stock MLX when VESPERFORGE_UPSCALE_FUSED=0,
// on CPU, or on unsupported dtypes and shapes).
Array nearest_upsample_2x(const Array& x);
Array bias_lrelu_fused(const Array& y, const Array& bias, float slope);
Array bias_scaled_residual_fused(const Array& x, const Array& y, const Array& bias,
                                 float scale, bool clip_fp16);

}  // namespace vf::upscale

extern "C" {

typedef struct VfUpscaleDesc {
    int32_t arch;
    int32_t scale;
    int32_t blocks;
    int32_t features;
    int32_t growth;
    int32_t unshuffle;
    int32_t pro;
    int32_t fp32;  // 0: FP16 execution (default), 1: FP32
} VfUpscaleDesc;

typedef struct VfTensor {
    const char* name;
    const float* data;
    const int64_t* shape;
    int32_t ndim;
} VfTensor;

typedef struct VfUpscaleRun {
    int32_t tiling;
    int32_t tile;
    int32_t halo;
    int32_t clamp;
} VfUpscaleRun;

typedef struct VfUpscaleStats {
    int64_t tiles;
    int64_t yields;
    int64_t se_barriers;
    int64_t halo;
} VfUpscaleStats;

typedef struct VfFrame VfFrame;
typedef struct VfUpscaler VfUpscaler;
typedef struct VfUpscaleRunHandle VfUpscaleRunHandle;
typedef void (*VfYield)(void* user);

// Host element types for frame transfers.
enum { VF_HOST_U8 = 0, VF_HOST_F16 = 1, VF_HOST_F32 = 2 };

VfUpscaler* vf_upscaler_new(const VfUpscaleDesc* desc, const VfTensor* tensors, size_t count, char* error,
                            size_t capacity) noexcept;
void vf_upscaler_free(VfUpscaler* model) noexcept;
// Create, step, take and free on the same device thread. A step returns 1
// after a tile (completed, or submitted under GPU RRDB 1-lag pipelining and
// drained on the next resume or stage end), 2 when take can return the output,
// or 0 on error.
VfUpscaleRunHandle* vf_upscaler_run_new(const VfUpscaler* model, const VfFrame* input, const VfUpscaleRun* options,
                                        char* error, size_t capacity) noexcept;
int32_t vf_upscaler_run_step(VfUpscaleRunHandle* handle, char* error, size_t capacity) noexcept;
VfFrame* vf_upscaler_run_take(VfUpscaleRunHandle* handle, char* error, size_t capacity) noexcept;
void vf_upscaler_run_free(VfUpscaleRunHandle* handle) noexcept;

VfFrame* vf_upscaler_run(const VfUpscaler* model, const VfFrame* input, const VfUpscaleRun* options,
                         VfYield yield, void* user, VfUpscaleStats* stats, char* error,
                         size_t capacity) noexcept;

// Frames hold [H, W, C] device arrays with values in [0, 1].
VfFrame* vf_frame_from_host(const void* data, int32_t host_type, int32_t height, int32_t width,
                            int32_t channels, char* error, size_t capacity) noexcept;
int vf_frame_to_host(const VfFrame* frame, int32_t host_type, void* out, size_t bytes, char* error,
                     size_t capacity) noexcept;
void vf_frame_info(const VfFrame* frame, int32_t* height, int32_t* width, int32_t* channels) noexcept;
void vf_frame_free(VfFrame* frame) noexcept;
VfFrame* vf_frame_resize(const VfFrame* frame, int32_t height, int32_t width, char* error,
                         size_t capacity) noexcept;
VfFrame* vf_frame_pad(const VfFrame* frame, int32_t top, int32_t left, int32_t bottom, int32_t right,
                      char* error, size_t capacity) noexcept;
VfFrame* vf_frame_crop(const VfFrame* frame, int32_t top, int32_t left, int32_t height, int32_t width,
                       char* error, size_t capacity) noexcept;
VfFrame* vf_frame_composite(const VfFrame* frame, float r, float g, float b, char* error,
                            size_t capacity) noexcept;
// Splits RGBA into RGB and alpha (1 channel), or merges them back.
int vf_frame_split_alpha(const VfFrame* frame, VfFrame** rgb, VfFrame** alpha, char* error,
                         size_t capacity) noexcept;
VfFrame* vf_frame_merge_alpha(const VfFrame* rgb, const VfFrame* alpha, char* error, size_t capacity) noexcept;

// CoreGraphics / ImageIO codecs. Decoded pixels are straight RGBA8 in sRGB
// with EXIF orientation applied. Buffers are released with vf_buffer_free.
int vf_image_decode(const uint8_t* bytes, size_t len, uint8_t** rgba, int32_t* width, int32_t* height,
                    int32_t* has_alpha, char* error, size_t capacity) noexcept;
// format: "png", "jpeg", "webp" (when the system has an encoder), "tiff".
int vf_image_encode(const uint8_t* pixels, int32_t width, int32_t height, int32_t channels,
                    const char* format, float quality, uint8_t** out, size_t* out_len, char* error,
                    size_t capacity) noexcept;
void vf_buffer_free(void* buffer) noexcept;

// MLX allocator telemetry (bytes).
void vf_upscale_memory(size_t* active, size_t* peak, size_t* cache) noexcept;
void vf_upscale_reset_peak(void) noexcept;
}
