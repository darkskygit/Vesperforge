#pragma once

// Staged sequential execution handle for MiniMax-H3-Image.
// Numerical reference: huggingface/diffusers@9e047a04 (Apache-2.0).

#include "h3_dit.hpp"
#include "h3_qwen3vl.hpp"
#include "h3_vae.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <sys/stat.h>
#include <utility>
#include <vector>

namespace vf {

// Keep the component file set and the identity of each resolved file across yields.
class StagedCheckpointFiles {
public:
    explicit StagedCheckpointFiles(std::filesystem::path path)
        : path_(std::move(path)), files_(capture()) {}

    const std::filesystem::path& check() const {
        try {
            if (capture() == files_) {
                return path_;
            }
        } catch (const std::runtime_error& err) {
            throw std::runtime_error("Staged checkpoint changed: " + path_.string() + ": " + err.what());
        }
        throw std::runtime_error("Staged checkpoint changed: " + path_.string());
    }

    struct File {
        std::filesystem::path name;
        dev_t device;
        ino_t inode;
        off_t size;
        timespec modified;
        timespec changed;

        bool operator==(const File& rhs) const {
            return name == rhs.name && device == rhs.device && inode == rhs.inode &&
                size == rhs.size && modified.tv_sec == rhs.modified.tv_sec &&
                modified.tv_nsec == rhs.modified.tv_nsec && changed.tv_sec == rhs.changed.tv_sec &&
                changed.tv_nsec == rhs.changed.tv_nsec;
        }
    };

    std::vector<File> safetensors_files() const {
        std::vector<File> out;
        for (const auto& f : files_) {
            if (f.name.extension() == ".safetensors") {
                out.push_back(f);
            }
        }
        return out;
    }

private:

    static File identify(const std::filesystem::path& path) {
        struct stat info{};
        if (::stat(path.c_str(), &info) != 0 || !S_ISREG(info.st_mode)) {
            throw std::runtime_error("Cannot inspect checkpoint file: " + path.string());
        }
#ifdef __APPLE__
        return {path.filename(), info.st_dev, info.st_ino, info.st_size, info.st_mtimespec, info.st_ctimespec};
#else
        return {path.filename(), info.st_dev, info.st_ino, info.st_size, info.st_mtim, info.st_ctim};
#endif
    }

    std::vector<File> capture() const {
        if (!std::filesystem::is_directory(path_)) {
            return {identify(path_)};
        }
        std::vector<File> files;
        for (const auto& entry : std::filesystem::directory_iterator(path_)) {
            const auto& path = entry.path();
            if (path.extension() == ".safetensors" || path.filename() == "config.json" ||
                path.filename() == "model.safetensors.index.json") {
                files.push_back(identify(path));
            }
        }
        std::sort(files.begin(), files.end(), [](const File& a, const File& b) {
            return a.name < b.name;
        });
        return files;
    }

    std::filesystem::path path_;
    std::vector<File> files_;
};

} // namespace vf

namespace vf::h3 {

enum class H3RunStage : int32_t {
    EncodeText = 0,
    PrepareDit = 1,
    WarmResidentDit = 2,
    DenoiseStep = 3,
    DecodeVae = 4,
    Done = 5,
};

struct H3ShardIdentity {
    const char* name;
    uint64_t device;
    uint64_t inode;
    uint64_t size;
    int64_t mtime_sec;
    int64_t mtime_nsec;
    int64_t ctime_sec;
    int64_t ctime_nsec;
};

struct H3RunRequest {
    const char* text_encoder;
    const char* transformer;
    const char* vae;
    const char* noise_file;
    const char* dump_stages_dir;
    const uint32_t* token_ids;
    size_t token_count;
    const int32_t* token_tags;
    const float* sigmas;
    size_t sigma_count;
    const float* latents_mean;
    const float* latents_std;
    int32_t width;
    int32_t height;
    uint64_t seed;
    const char* adaln_cache_dir;
    const uint8_t* adaln_weight_digest;
    const H3ShardIdentity* adaln_shards;
    size_t adaln_shard_count;
};

struct H3RunStep {
    H3RunStage stage;
    uint32_t step_index;
    uint32_t total_steps;
    uint32_t width;
    uint32_t height;
    bool done;
};

struct H3ImageReceipt {
    double total_seconds;
    double encode_seconds;
    double denoise_seconds;
    double decode_seconds;
    size_t steps;
};

struct H3ResidentWarmState {
    int resident_layers = 0;
    int num_layers = 0;
    int resident_available_layers = 0;
    int streamed_available_layers = 0;
};

// Creates an H3Run instance with custom model configs for synthetic C++ tests.
void* create_h3_run_with_configs(
    const H3RunRequest& req,
    const Qwen3VlConfig& enc_cfg,
    const H3DitConfig& dit_cfg,
    const H3VaeConfig& vae_cfg);

// Inspects resident and streamed layer availability for synthetic C++ tests.
H3ResidentWarmState inspect_h3_run_warm_state_for_test(const void* run);

} // namespace vf::h3

extern "C" {

int vf_h3_run_new(
    const vf::h3::H3RunRequest* req,
    void** out_run,
    char* error,
    size_t error_cap) noexcept;

int vf_h3_run_new_synthetic_for_test(
    const vf::h3::H3RunRequest* req,
    int32_t enc_layers,
    int32_t dit_layers,
    void** out_run,
    char* error,
    size_t error_cap) noexcept;

int vf_h3_run_step(
    void* run,
    vf::h3::H3RunStep* out_step,
    char* error,
    size_t error_cap) noexcept;

int vf_h3_run_take_rgb8(
    void* run,
    uint8_t** out_data,
    size_t* out_len,
    uint32_t* out_width,
    uint32_t* out_height,
    vf::h3::H3RunStep* out_step,
    char* error,
    size_t error_cap) noexcept;

void vf_h3_free_u8_buf(uint8_t* ptr) noexcept;

int vf_h3_run_write_png(
    void* run,
    const char* output_path,
    vf::h3::H3ImageReceipt* out_receipt,
    char* error,
    size_t error_cap) noexcept;

void vf_h3_run_free(void* run) noexcept;

} // extern "C"
