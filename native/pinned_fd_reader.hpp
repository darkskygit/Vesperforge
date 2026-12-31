#pragma once

#include <mlx/io.h>
#include <mlx/io/load.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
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
        fd_ = ::fcntl(source_fd, F_DUPFD_CLOEXEC, 0);
        if (fd_ < 0) {
            throw std::runtime_error("failed to duplicate shard descriptor for " + label_);
        }
        struct stat st {};
        if (::fstat(fd_, &st) != 0) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("failed to stat shard descriptor for " + label_);
        }
        if (!S_ISREG(st.st_mode)) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error(label_ + " is not a regular file");
        }
        size_ = static_cast<size_t>(st.st_size);
#ifdef __APPLE__
        // Bypass macOS UBC on large checkpoint shards so eager tensor materialization
        // does not double-buffer weights in both file cache and unified GPU memory.
        // XNU/APFS silently ignores F_NOCACHE unless offset, buffer, and length (except EOF)
        // are page-aligned, so unaligned SafeTensors reads bounce through an aligned buffer.
        // A caller that forces uncached reads gets an error instead of a cached read.
        if (force_nocache || size_ >= (16u << 20)) {
            if (::fcntl(fd_, F_NOCACHE, 1) == 0) {
                nocache_ = true;
            } else if (force_nocache) {
                const int error = errno;
                ::close(fd_);
                fd_ = -1;
                throw std::runtime_error("failed to disable cache for " + label_ + ": " +
                                         std::strerror(error));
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
    bool has_cloexec() const {
        if (fd_ < 0) {
            return false;
        }
        const int flags = ::fcntl(fd_, F_GETFD);
        return flags >= 0 && (flags & FD_CLOEXEC) != 0;
    }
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

    static bool is_aligned_direct_io(std::uintptr_t address, size_t n, size_t offset, size_t file_size) {
        return ((offset & (kPage - 1)) == 0) && ((address & (kPage - 1)) == 0) &&
            (((n & (kPage - 1)) == 0) || (offset + n == file_size));
    }

    // Reads `n` bytes at file `offset` straight into page-aligned memory. `do_pread(done, len,
    // file_off)` reads into the destination at byte `done`. After a short read that leaves the
    // destination off page alignment, `fallback(done, len, file_off)` reads the rest. Only the
    // callbacks touch memory, so the loop itself works on integers.
    template <typename PreadFn, typename FallbackFn>
    static void read_direct_nocache_loop(size_t n, size_t offset, PreadFn&& do_pread,
                                         FallbackFn&& fallback, const std::string& label) {
        size_t done = 0;
        while (done < n) {
            const size_t chunk = std::min(n - done, kMaxDirectPread);
            const ssize_t got = do_pread(done, chunk, offset + done);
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
                fallback(done, n - done, offset + done);
                return;
            }
        }
    }

    // Reads `n` bytes at file `offset` through a page-aligned bounce buffer of `bounce_size`
    // bytes. Every `do_pread(len, file_off)` fills the bounce buffer from its start at a
    // page-aligned `file_off`, so a short read never continues at an unaligned offset. After
    // a short read the next read starts again at the page that holds the first missing byte.
    // `copy(done, lead, len)` moves `len` bytes from bounce byte `lead` to destination byte
    // `done`.
    template <typename PreadFn, typename CopyFn>
    static void read_bounce_nocache_loop(size_t n, size_t offset, size_t file_size, size_t bounce_size,
                                         PreadFn&& do_pread, CopyFn&& copy, const std::string& label) {
        size_t done = 0;
        while (done < n) {
            const size_t file_off = offset + done;
            const size_t aligned_off = file_off & ~(kPage - 1);
            const size_t lead = file_off - aligned_off;
            const size_t take = std::min(n - done, bounce_size - lead);
            const size_t rounded_end = (file_off + take + kPage - 1) & ~(kPage - 1);
            const size_t read_len = std::min(file_size, rounded_end) - aligned_off;
            const ssize_t got = do_pread(read_len, aligned_off);
            if (got < 0) {
                if (errno == EINTR) {
                    continue;
                }
                throw std::runtime_error("failed to read shard descriptor for " + label);
            }
            // A regular file returns a short read only at its end, so a read that stops before
            // the first missing byte means the file shrank.
            if (static_cast<size_t>(got) <= lead) {
                throw std::runtime_error("unexpected EOF reading shard descriptor for " + label);
            }
            const size_t len = std::min(take, static_cast<size_t>(got) - lead);
            copy(done, lead, len);
            done += len;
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
            if (!is_aligned_direct_io(reinterpret_cast<std::uintptr_t>(data), n, offset, size_)) {
                read_aligned_nocache(data, n, offset);
                return;
            }
            read_direct_nocache_loop(
                n, offset,
                [this, data](size_t done, size_t len, size_t off) {
                    return ::pread(fd_, data + done, len, static_cast<off_t>(off));
                },
                [this, data](size_t done, size_t len, size_t off) {
                    read_aligned_nocache(data + done, len, off);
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
        char* const buffer = bounce.get();
        read_bounce_nocache_loop(
            n, offset, size_, bounce_size,
            [this, buffer](size_t len, size_t off) {
                return ::pread(fd_, buffer, len, static_cast<off_t>(off));
            },
            [data, buffer](size_t done, size_t lead, size_t len) {
                std::memcpy(data + done, buffer + lead, len);
            },
            label_);
    }
#endif

    int fd_ = -1;
    size_t size_ = 0;
    size_t pos_ = 0;
#ifdef __APPLE__
    bool nocache_ = false;
#endif
    std::string label_;
};

inline mlx::core::SafetensorsLoad load_safetensors_nocache(
    const std::filesystem::path& path, const char* context_label = "weight shard") {
    const char* label = context_label ? context_label : "weight shard";
    if (path.empty()) {
        throw std::invalid_argument(std::string(label) + " path is empty");
    }
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) {
        const int err = errno;
        throw std::runtime_error(std::string("Cannot open ") + label + ": " + path.string() +
                                 " (" + std::strerror(err) + ")");
    }
    std::shared_ptr<PinnedFdReader> reader;
    try {
        reader = std::make_shared<PinnedFdReader>(fd, path.string(), /*force_nocache=*/true);
    } catch (...) {
        ::close(fd);
        throw;
    }
    ::close(fd);
    return mlx::core::load_safetensors(std::move(reader), mlx::core::Device::cpu);
}

}  // namespace vf
