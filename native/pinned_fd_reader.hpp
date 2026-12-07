#pragma once

#include <mlx/io/load.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace vf {

// Reads a SafeTensors file through a duplicate of a descriptor that the caller opened and
// fingerprinted, so lazy MLX loads read the same inode even after the path is replaced.
class PinnedFdReader final : public mlx::core::io::Reader {
public:
    PinnedFdReader(int source_fd, std::string label, bool force_nocache = false)
        : label_(std::move(label)) {
        fd_ = ::dup(source_fd);
        if (fd_ < 0) {
            throw std::runtime_error("failed to duplicate shard descriptor for " + label_);
        }
        struct stat st {};
        if (::fstat(fd_, &st) != 0) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("failed to stat shard descriptor for " + label_);
        }
        size_ = static_cast<size_t>(st.st_size);
#ifdef __APPLE__
        // Bypass macOS UBC on large checkpoint shards so eager tensor materialization
        // does not double-buffer weights in both file cache and unified GPU memory.
        // XNU/APFS silently ignores F_NOCACHE unless offset, buffer, and length (except EOF)
        // are page-aligned, so unaligned SafeTensors reads bounce through an aligned buffer.
        if (force_nocache || size_ >= (16u << 20)) {
            if (::fcntl(fd_, F_NOCACHE, 1) == 0) {
                nocache_ = true;
            }
        }
#else
        (void)force_nocache;
#endif
    }

    PinnedFdReader(const PinnedFdReader&) = delete;
    PinnedFdReader& operator=(const PinnedFdReader&) = delete;

    ~PinnedFdReader() override {
        if (fd_ >= 0) {
            ::close(fd_);
        }
    }

    bool is_open() const override { return fd_ >= 0; }
    bool good() const override { return fd_ >= 0; }
    size_t tell() override { return pos_; }

    void seek(int64_t off, std::ios_base::seekdir way = std::ios_base::beg) override {
        int64_t base = 0;
        if (way == std::ios_base::cur) {
            base = static_cast<int64_t>(pos_);
        } else if (way == std::ios_base::end) {
            base = static_cast<int64_t>(size_);
        }
        const int64_t next = base + off;
        if (next < 0) {
            throw std::runtime_error("negative seek offset for " + label_);
        }
        pos_ = static_cast<size_t>(next);
    }

    void read(char* data, size_t n) override {
        read(data, n, pos_);
        pos_ += n;
    }

    static constexpr size_t kPage = 16384;
    static constexpr size_t kMaxDirectPread = static_cast<size_t>(INT32_MAX) & ~(kPage - 1);

    static bool is_aligned_direct_io(const void* data, size_t n, size_t offset, size_t file_size) {
        return ((offset & (kPage - 1)) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(data) & (kPage - 1)) == 0) &&
            (((n & (kPage - 1)) == 0) || (offset + n == file_size));
    }

    template <typename PreadFn, typename FallbackFn>
    static void read_direct_nocache_loop(char* data, size_t n, size_t offset,
                                         PreadFn&& do_pread, FallbackFn&& fallback,
                                         const std::string& label) {
        size_t done = 0;
        while (done < n) {
            const size_t chunk = std::min(n - done, kMaxDirectPread);
            const ssize_t got = do_pread(data + done, chunk, offset + done);
            if (got < 0) {
                if (errno == EINTR) {
                    continue;
                }
                throw std::runtime_error("failed to read shard descriptor for " + label);
            }
            if (got == 0) {
                throw std::runtime_error("unexpected EOF reading shard descriptor for " + label);
            }
            done += static_cast<size_t>(got);
            if (done < n && (static_cast<size_t>(got) & (kPage - 1)) != 0) {
                // An unaligned short read shifts both pointer and file offset off page alignment.
                fallback(data + done, n - done, offset + done);
                return;
            }
        }
    }

    void read(char* data, size_t n, size_t offset) override {
        if (n == 0) {
            return;
        }
        if (offset > size_ || n > size_ - offset) {
            throw std::runtime_error("unexpected EOF reading shard descriptor for " + label_);
        }
#ifdef __APPLE__
        if (nocache_) {
            if (!is_aligned_direct_io(data, n, offset, size_)) {
                read_aligned_nocache(data, n, offset);
                return;
            }
            read_direct_nocache_loop(
                data, n, offset,
                [this](char* dst, size_t len, size_t off) {
                    return ::pread(fd_, dst, len, static_cast<off_t>(off));
                },
                [this](char* dst, size_t len, size_t off) {
                    read_aligned_nocache(dst, len, off);
                },
                label_);
            return;
        }
#endif
        pread_exact(data, n, offset);
    }

    std::string label() const override { return "fd:" + label_; }

private:
    void pread_exact(char* data, size_t n, size_t offset) {
        size_t done = 0;
        while (done < n) {
            const size_t chunk = std::min(n - done, kMaxDirectPread);
            const ssize_t got = ::pread(fd_, data + done, chunk, static_cast<off_t>(offset + done));
            if (got < 0) {
                if (errno == EINTR) {
                    continue;
                }
                throw std::runtime_error("failed to read shard descriptor for " + label_);
            }
            if (got == 0) {
                throw std::runtime_error("unexpected EOF reading shard descriptor for " + label_);
            }
            done += static_cast<size_t>(got);
        }
    }

#ifdef __APPLE__
    void read_aligned_nocache(char* data, size_t n, size_t offset) {
        constexpr size_t kMaxBounce = 4u << 20;
        const size_t first_aligned = offset & ~(kPage - 1);
        const size_t span_hint = (offset - first_aligned) + n;
        size_t bounce_size = std::min(kMaxBounce, ((span_hint + kPage - 1) & ~(kPage - 1)));
        if (bounce_size < kPage) {
            bounce_size = kPage;
        }
        void* raw = nullptr;
        if (::posix_memalign(&raw, kPage, bounce_size) != 0 || !raw) {
            throw std::bad_alloc();
        }
        std::unique_ptr<char, decltype(&std::free)> bounce(static_cast<char*>(raw), &std::free);

        size_t done = 0;
        while (done < n) {
            const size_t file_off = offset + done;
            const size_t aligned_off = file_off & ~(kPage - 1);
            const size_t lead = file_off - aligned_off;
            const size_t take = std::min(n - done, bounce_size - lead);
            const size_t end_needed = file_off + take;
            const size_t rounded_end = (end_needed + kPage - 1) & ~(kPage - 1);
            const size_t aligned_end = std::min(size_, rounded_end);
            const size_t read_len = aligned_end - aligned_off;
            pread_exact(bounce.get(), read_len, aligned_off);
            std::memcpy(data + done, bounce.get() + lead, take);
            done += take;
        }
    }
#endif

    int fd_ = -1;
    size_t size_ = 0;
    size_t pos_ = 0;
    bool nocache_ = false;
    std::string label_;
};

}  // namespace vf
