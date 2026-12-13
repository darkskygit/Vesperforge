#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

extern "C" {
struct VfVision;
struct VfImageEmbedding;
struct VfRgbImage;

struct VfRgbView {
    const uint8_t* pixels;
    size_t len;
    uint32_t width;
    uint32_t height;
};

VfVision* vf_vision_load(const char* shard, uint32_t output_width, char* error, size_t error_capacity);
VfVision* vf_vision_load_shards(
    const char* const* shards,
    size_t count,
    const char* prefix,
    uint32_t output_width,
    char* error,
    size_t error_capacity);
VfVision* vf_glm_vision_load(const char* const* shards, size_t count, char* error, size_t capacity);
VfVision* vf_inkling2_vision_load(
    const char* const* shards,
    size_t count,
    uint32_t num_hidden_layers,
    uint32_t output_width,
    float layer_norm_eps,
    float rope_theta,
    bool projector_bias,
    char* error,
    size_t error_capacity);
VfVision* vf_deepseek41_vision_load(
    const char* const* shards,
    size_t count,
    uint32_t num_hidden_layers,
    uint32_t output_width,
    char* error,
    size_t error_capacity);
uint64_t vf_vision_weight_bytes(const VfVision* vision);
void vf_vision_free(VfVision* vision);

// The view borrows pixels until the returned image is freed.
VfRgbImage* vf_vision_read_rgb(const char* path, VfRgbView* view, char* error, size_t error_capacity);
VfRgbImage* vf_vision_read_rgb_bytes(
    const uint8_t* data,
    size_t len,
    uint32_t max_pixels,
    VfRgbView* view,
    char* error,
    size_t error_capacity);
VfRgbImage* vf_vision_read_rgb_bytes_checkerboard(
    const uint8_t* data,
    size_t len,
    uint32_t max_pixels,
    VfRgbView* view,
    char* error,
    size_t error_capacity);
void vf_vision_free_rgb(VfRgbImage* image);

bool vf_vision_patch_coordinates(
    uint32_t grid_h,
    uint32_t grid_w,
    int32_t* patch_y,
    int32_t* patch_x,
    size_t patch_count);

VfImageEmbedding* vf_vision_encode(
    const VfVision* vision,
    const float* pixels,
    uint32_t grid_h,
    uint32_t grid_w,
    uint32_t patch_extent,
    char* error,
    size_t error_capacity);

VfImageEmbedding* vf_vision_encode_coords(
    const VfVision* vision,
    const float* pixels,
    size_t pixel_count,
    const int32_t* patch_y,
    const int32_t* patch_x,
    size_t patch_count,
    uint32_t grid_h,
    uint32_t grid_w,
    uint32_t patch_extent,
    char* error,
    size_t error_capacity);

VfImageEmbedding* vf_vision_encode_coords_thw(
    const VfVision* vision,
    const float* pixels,
    size_t pixel_count,
    const int32_t* patch_y,
    const int32_t* patch_x,
    size_t patch_count,
    uint32_t grid_t,
    uint32_t grid_h,
    uint32_t grid_w,
    uint32_t patch_extent,
    char* error,
    size_t error_capacity);

VfImageEmbedding* vf_inkling2_vision_encode(
    const VfVision* vision,
    const float* pixels,
    size_t pixel_count,
    uint32_t grid_rows,
    uint32_t grid_cols,
    char* error,
    size_t error_capacity);

VfImageEmbedding* vf_deepseek41_vision_encode(
    const VfVision* vision,
    const float* pixels,
    size_t pixel_count,
    uint32_t grid_h,
    uint32_t grid_w,
    char* error,
    size_t error_capacity);

size_t vf_vision_embedding_rows(const VfImageEmbedding* embedding);
void vf_vision_embedding_free(VfImageEmbedding* embedding);
bool vf_vision_embedding_copy(
    const VfImageEmbedding* embedding,
    float* output,
    size_t count,
    char* error,
    size_t error_capacity);
}


namespace mlx::core {
class array;
}

const mlx::core::array& vf_vision_embedding_array(const void* embedding);
