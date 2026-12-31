#pragma once

#include "pinned_fd_reader.hpp"
#include "stream_sync.hpp"

#include <mlx/array.h>
#include <mlx/io/load.h>
#include <mlx/ops.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vf {
namespace mx = mlx::core;

// Aggregate the header and tensor writes so macOS can bypass the page cache.
class UncachedFileWriter final : public mx::io::Writer {
public:
    using CancelFn = bool (*)(const void*);
    enum class Sync { normal, full, full_or_normal };
    enum class Publish { direct, atomic };

private:
    static constexpr size_t capacity = 4u << 20;
    static constexpr size_t page = vf::PinnedFdReader::kPage;
    std::string path_;
    std::string destination_;
    std::unique_ptr<void, decltype(&std::free)> buffer_{nullptr, &std::free};
    int fd_ = -1;
    size_t written_ = 0, buffered_ = 0;
    CancelFn cancel_ = nullptr;
    const void* cancel_ctx_ = nullptr;

    void check_cancelled() const {
        if (cancel_ && cancel_(cancel_ctx_)) {
            throw std::system_error(ECANCELED, std::generic_category(), "cache save cancelled");
        }
    }

    void flush() {
        check_cancelled();
        const auto* data = static_cast<const char*>(buffer_.get());
        size_t done = 0, furthest = 0;
        while (done < buffered_) {
            check_cancelled();
            const auto n = ::write(fd_, data + done, buffered_ - done);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) fail("write ", n < 0 ? errno : EIO);
            done += static_cast<size_t>(n);
            // Replay a partial page at its aligned offset after a short sequential write.
            if (const size_t tail = done % page; tail && done < buffered_ && written_ % page == 0) {
                if (done <= furthest) fail("write ", EIO);
                furthest = done;
                off_t pos;
                do { pos = ::lseek(fd_, -static_cast<off_t>(tail), SEEK_CUR); }
                while (pos < 0 && errno == EINTR);
                if (pos < 0) fail("seek ", errno);
                done -= tail;
            }
        }
        written_ += buffered_;
        buffered_ = 0;
    }
    [[noreturn]] void fail(const char* action, int error) const {
        throw std::system_error(error, std::generic_category(), action + path_);
    }
public:
    explicit UncachedFileWriter(const char* path, CancelFn cancel = nullptr,
                                const void* cancel_ctx = nullptr)
        : UncachedFileWriter(path, Publish::direct, cancel, cancel_ctx) {}

    UncachedFileWriter(const char* path, Publish publish, CancelFn cancel = nullptr,
                       const void* cancel_ctx = nullptr)
        : cancel_(cancel), cancel_ctx_(cancel_ctx) {
        if (publish == Publish::atomic && (!path || *path == '\0')) {
            throw std::invalid_argument("empty atomic output path");
        }
        path_ = path;
        if (publish == Publish::atomic) {
            destination_ = path_;
            path_ += ".part";
        }
        void* buffer = nullptr;
        if (::posix_memalign(&buffer, page, capacity) != 0) throw std::bad_alloc();
        buffer_.reset(buffer);
        fd_ = ::open(path_.c_str(), O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, 0644);
        if (fd_ < 0) fail("open ", errno);
#ifdef __APPLE__
        if (::fcntl(fd_, F_NOCACHE, 1) < 0) {
            const int error = errno;
            ::close(fd_);
            if (!destination_.empty()) ::unlink(path_.c_str());
            fail("disable cache for ", error);
        }
#endif
    }
    ~UncachedFileWriter() override {
        if (is_open()) ::close(fd_);
        if (!destination_.empty()) ::unlink(path_.c_str());
    }
    bool is_open() const override { return fd_ >= 0; }
    bool good() const override { return is_open(); }
    size_t tell() override { return written_ + buffered_; }
    std::string label() const override { return path_; }
    void seek(int64_t off, std::ios_base::seekdir way = std::ios_base::beg) override {
        flush();
        check_cancelled();
        const int origin = way == std::ios_base::beg ? SEEK_SET :
                           way == std::ios_base::cur ? SEEK_CUR : SEEK_END;
        const auto pos = ::lseek(fd_, off, origin);
        if (pos < 0) fail("seek ", errno);
        written_ = static_cast<size_t>(pos);
    }
    void write(const char* data, size_t n) override {
        if (!is_open()) throw std::runtime_error("write to closed file " + path_);
        check_cancelled();
        while (n > 0) {
            const size_t count = std::min(n, capacity - buffered_);
            std::memcpy(static_cast<char*>(buffer_.get()) + buffered_, data, count);
            data += count;
            n -= count;
            buffered_ += count;
            if (buffered_ == capacity) flush();
        }
    }
    void finish(Sync sync = Sync::normal) {
        flush();
        check_cancelled();
        int status = -1;
#ifdef __APPLE__
        if (sync != Sync::normal) {
            do { status = ::fcntl(fd_, F_FULLFSYNC); } while (status < 0 && errno == EINTR);
            if (status < 0 && sync == Sync::full) fail("sync ", errno);
        }
#else
        (void)sync;
#endif
        if (status < 0) {
            do { status = ::fsync(fd_); } while (status < 0 && errno == EINTR);
            if (status < 0) fail("sync ", errno);
        }
        if (::close(std::exchange(fd_, -1)) != 0) fail("close ", errno);
        if (!destination_.empty()) {
            if (::rename(path_.c_str(), destination_.c_str()) != 0) fail("rename ", errno);
            destination_.clear();
        }
    }
};

inline const char* safetensors_dtype(mx::Dtype dtype) {
    switch (dtype) {
    case mx::bool_: return "BOOL";
    case mx::uint8: return "U8";
    case mx::uint16: return "U16";
    case mx::uint32: return "U32";
    case mx::uint64: return "U64";
    case mx::int8: return "I8";
    case mx::int16: return "I16";
    case mx::int32: return "I32";
    case mx::int64: return "I64";
    case mx::float16: return "F16";
    case mx::bfloat16: return "BF16";
    case mx::float32: return "F32";
    case mx::float64: return "F64";
    default: break;
    }
    throw std::runtime_error("unsupported SafeTensors dtype");
}

inline void append_json_string(std::string& out, std::string_view value) {
    static constexpr char hex[] = "0123456789abcdef";
    out.push_back('"');
    for (unsigned char ch : value) {
        switch (ch) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (ch < 0x20) {
                out += "\\u00";
                out.push_back(hex[(ch >> 4) & 0xf]);
                out.push_back(hex[ch & 0xf]);
            } else {
                out.push_back(static_cast<char>(ch));
            }
            break;
        }
    }
    out.push_back('"');
}

// Tensors must already be evaluated and row contiguous.
inline void write_evaluated_safetensors_nocache(
    const char* path, const std::unordered_map<std::string, mx::array>& tensors,
    const std::unordered_map<std::string, std::string>& meta = {},
    UncachedFileWriter::Sync sync = UncachedFileWriter::Sync::normal,
    UncachedFileWriter::Publish publish = UncachedFileWriter::Publish::direct,
    UncachedFileWriter::CancelFn cancel = nullptr, const void* cancel_ctx = nullptr) {
    if (cancel && cancel(cancel_ctx)) {
        throw std::system_error(ECANCELED, std::generic_category(), "cache save cancelled");
    }
    std::vector<std::pair<std::string_view, const mx::array*>> ordered;
    ordered.reserve(tensors.size());
    for (const auto& [name, tensor] : tensors) {
        ordered.emplace_back(name, &tensor);
    }
    std::sort(ordered.begin(), ordered.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    std::string header;
    header.reserve(4096);
    header.push_back('{');
    bool first = true;
    if (!meta.empty()) {
        std::vector<std::pair<std::string_view, std::string_view>> ordered_meta;
        ordered_meta.reserve(meta.size());
        for (const auto& [k, v] : meta) {
            ordered_meta.emplace_back(k, v);
        }
        std::sort(ordered_meta.begin(), ordered_meta.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        append_json_string(header, "__metadata__");
        header += ":{";
        for (size_t i = 0; i < ordered_meta.size(); ++i) {
            if (i > 0) header.push_back(',');
            append_json_string(header, ordered_meta[i].first);
            header.push_back(':');
            append_json_string(header, ordered_meta[i].second);
        }
        header.push_back('}');
        first = false;
    }

    uint64_t offset = 0;
    for (const auto& [name, tensor] : ordered) {
        if (!first) header.push_back(',');
        first = false;
        const char* dtype = safetensors_dtype(tensor->dtype());
        const uint64_t bytes = static_cast<uint64_t>(tensor->nbytes());
        if (bytes > std::numeric_limits<uint64_t>::max() - offset) {
            throw std::overflow_error("SafeTensors payload offset overflow");
        }
        const uint64_t end = offset + bytes;
        append_json_string(header, name);
        header += ":{\"dtype\":\"";
        header += dtype;
        header += "\",\"shape\":[";
        for (size_t dim = 0; dim < tensor->ndim(); ++dim) {
            if (dim > 0) header.push_back(',');
            header += std::to_string(tensor->shape(static_cast<int>(dim)));
        }
        header += "],\"data_offsets\":[";
        header += std::to_string(offset);
        header.push_back(',');
        header += std::to_string(end);
        header += "]}";
        offset = end;
    }
    header.push_back('}');
    while ((header.size() & 7u) != 0) {
        header.push_back(' ');
    }

    const uint64_t header_len = static_cast<uint64_t>(header.size());
    char len_bytes[8];
    for (int i = 0; i < 8; ++i) {
        len_bytes[i] = static_cast<char>((header_len >> (8 * i)) & 0xffu);
    }

    UncachedFileWriter writer(path, publish, cancel, cancel_ctx);
    writer.write(len_bytes, sizeof(len_bytes));
    writer.write(header.data(), header.size());
    for (const auto& [_, tensor] : ordered) {
        const size_t nbytes = tensor->nbytes();
        if (nbytes > 0) {
            writer.write(tensor->data<const char>(), nbytes);
        }
    }
    writer.finish(sync);
}

inline void save_safetensors_nocache(
    const char* path, std::unordered_map<std::string, mx::array>& tensors,
    const std::unordered_map<std::string, std::string>& meta = {},
    UncachedFileWriter::Sync sync = UncachedFileWriter::Sync::full_or_normal,
    UncachedFileWriter::Publish publish = UncachedFileWriter::Publish::atomic) {
    if (!path || *path == '\0') {
        throw std::invalid_argument("empty SafeTensors output path");
    }
    // Lazy views only report their actual layout after evaluation.
    std::vector<mx::array> pending;
    for (const auto& [_, tensor] : tensors) {
        if (!tensor.is_available() || tensor.has_primitive()) {
            pending.push_back(tensor);
        }
    }
    if (!pending.empty()) {
        mx::eval(pending);
        pending.clear();
    }
    for (auto& [_, tensor] : tensors) {
        if (!tensor.flags().row_contiguous) {
            tensor = mx::contiguous(tensor);
            pending.push_back(tensor);
        }
    }
    if (!pending.empty()) {
        mx::eval(pending);
    }
    vf::sync_current_thread_streams();
    write_evaluated_safetensors_nocache(path, tensors, meta, sync, publish);
}

}  // namespace vf
