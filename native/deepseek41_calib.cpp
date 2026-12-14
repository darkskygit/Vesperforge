// Layer by layer teacher forward of DeepSeek-V4.1 for calibration. See deepseek41_calib.hpp.

#include "deepseek41_calib.hpp"

#include "deepseek41_gptq.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <future>
#include <limits>
#include <stdexcept>

namespace vf::dsv41::calib {
namespace {

constexpr char kMagic[8] = {'V', 'F', 'D', 'S', 'C', 'A', 'L', '1'};

void sync_parent(const std::string& path) {
    auto parent = std::filesystem::path(path).parent_path();
    if (parent.empty()) {
        parent = ".";
    }
    const int fd = ::open(parent.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw std::runtime_error("cannot open " + parent.string() + ": " + std::strerror(errno));
    }
    const int status = ::fsync(fd);
    ::close(fd);
    if (status != 0) {
        throw std::runtime_error("cannot sync " + parent.string() + ": " + std::strerror(errno));
    }
}

int dtype_code(mx::Dtype dtype) {
    if (dtype == mx::bfloat16) return 1;
    if (dtype == mx::float32) return 2;
    if (dtype == mx::int32) return 3;
    if (dtype == mx::uint32) return 4;
    if (dtype == mx::uint8) return 5;
    if (dtype == mx::bool_) return 6;
    if (dtype == mx::float16) return 7;
    throw std::invalid_argument("calibration state holds an unsupported dtype");
}

mx::Dtype dtype_of(int code) {
    switch (code) {
    case 1: return mx::bfloat16;
    case 2: return mx::float32;
    case 3: return mx::int32;
    case 4: return mx::uint32;
    case 5: return mx::uint8;
    case 6: return mx::bool_;
    case 7: return mx::float16;
    }
    throw std::runtime_error("calibration state file holds an unknown dtype");
}

std::string os_error(const std::string& what, const std::string& path) {
    return what + " " + path + ": " + std::strerror(errno);
}

// Buffered writes to `path.part`, bypassing the page cache. `commit` makes the file durable
// and renames it over `path`.
class Writer {
public:
    explicit Writer(std::string path) : path_(std::move(path)), part_(path_ + ".part") {
        fd_ = ::open(part_.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (fd_ < 0) {
            throw std::runtime_error(os_error("cannot write calibration state", part_));
        }
        ::fcntl(fd_, F_NOCACHE, 1);
        buffer_.reserve(kBuffer);
    }
    Writer(const Writer&) = delete;
    Writer& operator=(const Writer&) = delete;
    ~Writer() {
        if (fd_ >= 0) {
            ::close(fd_);
            ::unlink(part_.c_str());
        }
    }
    void bytes(const void* data, size_t size) {
        const auto* p = static_cast<const uint8_t*>(data);
        while (size > 0) {
            const size_t take = std::min(size, kBuffer - buffer_.size());
            buffer_.insert(buffer_.end(), p, p + take);
            p += take;
            size -= take;
            if (buffer_.size() == kBuffer) {
                flush();
            }
        }
    }
    void u64(uint64_t value) { bytes(&value, sizeof(value)); }
    void i32(int32_t value) { bytes(&value, sizeof(value)); }
    void array(const Array& input) {
        auto a = mx::contiguous(input);
        mx::eval(a);
        i32(dtype_code(a.dtype()));
        i32(int32_t(a.ndim()));
        for (int dim : a.shape()) {
            i32(dim);
        }
        u64(a.nbytes());
        bytes(a.data<uint8_t>(), a.nbytes());
    }
    void optional(const std::optional<Array>& a) {
        i32(a.has_value() ? 1 : 0);
        if (a) {
            array(*a);
        }
    }
    void arrays(const std::vector<Array>& list) {
        u64(list.size());
        for (const auto& a : list) {
            array(a);
        }
    }
    void commit() {
        flush();
        if (::fcntl(fd_, F_FULLFSYNC) != 0 && ::fsync(fd_) != 0) {
            throw std::runtime_error(os_error("cannot sync calibration state", part_));
        }
        const int fd = fd_;
        fd_ = -1;
        if (::close(fd) != 0) {
            ::unlink(part_.c_str());
            throw std::runtime_error(os_error("cannot close calibration state", part_));
        }
        if (::rename(part_.c_str(), path_.c_str()) != 0) {
            ::unlink(part_.c_str());
            throw std::runtime_error(os_error("cannot rename calibration state", path_));
        }
        sync_parent(path_);
    }

private:
    static constexpr size_t kBuffer = size_t(8) << 20;

    void flush() {
        size_t done = 0;
        while (done < buffer_.size()) {
            const ssize_t n = ::write(fd_, buffer_.data() + done, buffer_.size() - done);
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                throw std::runtime_error(os_error("short write of calibration state", part_));
            }
            done += size_t(n);
        }
        buffer_.clear();
    }

    std::string path_;
    std::string part_;
    int fd_ = -1;
    std::vector<uint8_t> buffer_;
};

// Reads that never pass the end of the file: every count and size is checked against the
// bytes left before anything is allocated.
class Reader {
public:
    explicit Reader(const std::string& path) : path_(path) {
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) {
            throw std::runtime_error(os_error("cannot read calibration state", path));
        }
        struct stat info {};
        if (::fstat(fd_, &info) != 0) {
            ::close(fd_);
            throw std::runtime_error(os_error("cannot stat calibration state", path));
        }
        ::fcntl(fd_, F_NOCACHE, 1);
        left_ = uint64_t(info.st_size);
    }
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;
    ~Reader() { ::close(fd_); }

    uint64_t left() const { return left_; }

    void bytes(void* data, uint64_t size) {
        need(size);
        auto* p = static_cast<uint8_t*>(data);
        while (size > 0) {
            const size_t take = size_t(std::min<uint64_t>(size, uint64_t(1) << 30));
            const ssize_t n = ::pread(fd_, p, take, off_t(offset_));
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                throw std::runtime_error(os_error("cannot read calibration state", path_));
            }
            p += n;
            size -= uint64_t(n);
            offset_ += uint64_t(n);
            left_ -= uint64_t(n);
        }
    }
    // Fail unless `size` bytes remain.
    void need(uint64_t size) const {
        if (size > left_) {
            throw std::runtime_error("truncated calibration state " + path_);
        }
    }
    // A count of items that take at least `min_bytes` each.
    uint64_t count(uint64_t min_bytes) {
        const uint64_t n = u64();
        if (min_bytes > 0 && n > left_ / min_bytes) {
            throw std::runtime_error("calibration state count passes the end of " + path_);
        }
        return n;
    }
    uint64_t u64() {
        uint64_t v = 0;
        bytes(&v, sizeof(v));
        return v;
    }
    int32_t i32() {
        int32_t v = 0;
        bytes(&v, sizeof(v));
        return v;
    }
    Array array() {
        const auto dtype = dtype_of(i32());
        const int ndim = i32();
        if (ndim < 0 || ndim > 8) {
            throw std::runtime_error("calibration state array rank out of range");
        }
        mx::Shape shape(ndim);
        uint64_t elements = 1;
        for (auto& dim : shape) {
            dim = i32();
            if (dim < 0 || __builtin_mul_overflow(elements, uint64_t(dim), &elements)) {
                throw std::runtime_error("calibration state array has an invalid shape");
            }
        }
        uint64_t expected = 0;
        if (__builtin_mul_overflow(elements, uint64_t(mx::size_of(dtype)), &expected)) {
            throw std::runtime_error("calibration state array has an invalid shape");
        }
        const uint64_t size = u64();
        if (size != expected) {
            throw std::runtime_error("calibration state array size does not match its shape");
        }
        need(size);
        auto buffer = mx::allocator::malloc(std::max<size_t>(size_t(size), 1));
        bytes(buffer.buffer().raw_ptr(), size);
        return Array(std::move(buffer), shape, dtype);
    }
    std::optional<Array> optional() {
        if (i32() == 0) {
            return std::nullopt;
        }
        return array();
    }
    std::vector<Array> arrays() {
        // An array takes at least its dtype, rank and size fields.
        const uint64_t n = count(16);
        std::vector<Array> list;
        list.reserve(n);
        for (uint64_t i = 0; i < n; ++i) {
            list.push_back(array());
        }
        return list;
    }
    std::vector<uint8_t> blob() {
        const uint64_t size = count(1);
        std::vector<uint8_t> out(size);
        bytes(out.data(), size);
        return out;
    }

private:
    std::string path_;
    int fd_ = -1;
    uint64_t offset_ = 0;
    uint64_t left_ = 0;
};

// copy_planar_rows_into writes the main bytes, then the index bytes.
struct PlanarSink {
    std::vector<uint8_t>* parts[2];
    int next = 0;
    void bytes(const uint8_t* data, size_t size) {
        auto& out = *parts[next++];
        out.assign(data, data + size);
    }
};

void eval_chunk(const ChunkState& chunk, const Session& session) {
    std::vector<Array> roots{chunk.h, chunk.pre_mix};
    for (const auto* a : {&chunk.shared.topk_idxs, &chunk.shared.cand_blocks, &chunk.shared.cand_mask}) {
        if (*a) {
            roots.push_back(**a);
        }
    }
    for (const auto& pool : session.global_pools) {
        pool.collect_unevaluated_slab_roots(roots);
    }
    mx::eval(roots);
}

}  // namespace

CalibWindowState begin_window(const Model& model, std::span<const int32_t> tokens, int chunk_rows) {
    const Config& cfg = model.config;
    if (tokens.empty() || chunk_rows <= 0) {
        throw std::invalid_argument("a calibration window needs tokens and a positive chunk size");
    }
    CalibWindowState state;
    state.tokens.assign(tokens.begin(), tokens.end());
    state.pools.resize(cfg.kv_sources.size());
    for (size_t start = 0; start < tokens.size(); start += size_t(chunk_rows)) {
        const size_t length = std::min(tokens.size() - start, size_t(chunk_rows));
        auto emb = embed_tokens(model, tokens.subspan(start, length));
        ChunkState chunk;
        chunk.start = int(start);
        chunk.length = int(length);
        chunk.h = mx::contiguous(
            mx::broadcast_to(mx::expand_dims(emb, 1), {int(length), cfg.hc_mult, cfg.hidden_size}));
        chunk.pre_mix = mx::contiguous(make_identity_pre_mix(int(length), cfg.hc_mult));
        mx::eval(chunk.h, chunk.pre_mix);
        state.chunks.push_back(std::move(chunk));
    }
    return state;
}

void run_layer(const Model& model, int layer, CalibWindowState& state, const EngramForChunk& engram,
               vf::precision::Plan plan, const TapForChunk& tap) {
    const Config& cfg = model.config;
    if (layer != state.next_layer) {
        throw std::logic_error("calibration layers must run in order");
    }
    if (state.pools.size() != cfg.kv_sources.size()) {
        throw std::invalid_argument("calibration state does not match the model's KV sources");
    }
    const bool reads_engram = cfg.has_engram(layer);
    if (reads_engram && !engram) {
        throw std::invalid_argument("layer " + std::to_string(layer) + " reads Engram and has no Engram inputs");
    }
    Session session(cfg);
    for (size_t i = 0; i < state.pools.size(); ++i) {
        const auto& rows = state.pools[i];
        if (rows.rows == 0) {
            continue;
        }
        auto& pool = session.global_pools[i];
        pool.allocate_restored_slab(rows.rows);
        pool.write_restored_rows(0, rows.main, rows.index, rows.rows);
        pool.set_restored_rows(rows.rows);
    }
    // A pass that stops after the weighted activations leaves the window as it was.
    bool probe = false;
    std::vector<ChunkState> outputs;
    outputs.reserve(state.chunks.size());
    for (size_t c = 0; c < state.chunks.size(); ++c) {
        const auto& chunk = state.chunks[c];
        HessianTap* chunk_tap = tap ? tap(c) : nullptr;
        probe = probe || (chunk_tap && chunk_tap->pass_a_only);
        ChunkState next = chunk;
        session.cursor = chunk.start;
        const EngramBatchInput* inputs = reads_engram ? engram(c) : nullptr;
        if (reads_engram && !inputs) {
            throw std::invalid_argument("layer " + std::to_string(layer) + " has no Engram inputs for chunk " +
                                        std::to_string(c));
        }
        auto [h, pre_mix] = forward_prefill_layer(model, layer, chunk.h, chunk.pre_mix, session, next.shared,
                                                  inputs, plan, chunk_tap);
        next.h = std::move(h);
        next.pre_mix = std::move(pre_mix);
        eval_chunk(next, session);
        if (chunk_tap) {
            std::vector<Array> taps;
            for (const auto* a : {&chunk_tap->x_ffn, &chunk_tap->indices, &chunk_tap->route_weights,
                                  &chunk_tap->weighted_act, &chunk_tap->expert_ids}) {
                if (*a) {
                    taps.push_back(**a);
                }
            }
            mx::eval(taps);
        }
        outputs.push_back(std::move(next));
    }
    if (probe) {
        return;
    }
    state.chunks = std::move(outputs);
    if (cfg.compress_ratio(layer) > 0 && cfg.is_kv_source(layer)) {
        const int owner = cfg.kv_source_index(layer);
        const auto& pool = session.global_pools[size_t(owner)];
        auto& rows = state.pools[size_t(owner)];
        rows.rows = pool.length();
        PlanarSink sink{{&rows.main, &rows.index}};
        pool.copy_planar_rows_into(0, pool.length(), sink);
    }
    state.next_layer = layer + 1;
}

std::vector<Array> readout(const Model& model, const CalibWindowState& state) {
    if (state.next_layer != model.config.num_layers) {
        throw std::logic_error("readout needs every layer to have run");
    }
    std::vector<Array> logits;
    for (const auto& chunk : state.chunks) {
        logits.push_back(forward_readout(model, chunk.h, chunk.pre_mix));
    }
    mx::eval(logits);
    return logits;
}

void write_window(const CalibWindowState& state, const std::string& path) {
    Writer out(path);
    out.bytes(kMagic, sizeof(kMagic));
    out.i32(state.next_layer);
    out.u64(state.tokens.size());
    out.bytes(state.tokens.data(), state.tokens.size() * sizeof(int32_t));
    out.u64(state.chunks.size());
    for (const auto& chunk : state.chunks) {
        out.i32(chunk.start);
        out.i32(chunk.length);
        out.array(chunk.h);
        out.array(chunk.pre_mix);
        const auto& shared = chunk.shared;
        out.optional(shared.topk_idxs);
        out.optional(shared.cand_blocks);
        out.optional(shared.cand_mask);
        out.arrays(shared.topk_by_row);
        out.arrays(shared.cand_blocks_by_row);
        out.arrays(shared.cand_by_row);
        out.i32(shared.swa_valid_start);
    }
    out.u64(state.pools.size());
    for (const auto& pool : state.pools) {
        out.i32(pool.rows);
        out.u64(pool.main.size());
        out.bytes(pool.main.data(), pool.main.size());
        out.u64(pool.index.size());
        out.bytes(pool.index.data(), pool.index.size());
    }
    out.commit();
}

CalibWindowState read_window(const std::string& path) {
    Reader in(path);
    char magic[sizeof(kMagic)];
    in.bytes(magic, sizeof(magic));
    if (std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
        throw std::runtime_error(path + " is not a DeepSeek calibration state");
    }
    CalibWindowState state;
    state.next_layer = in.i32();
    state.tokens.resize(in.count(sizeof(int32_t)));
    in.bytes(state.tokens.data(), state.tokens.size() * sizeof(int32_t));
    // A chunk takes at least its start, length, two arrays and the shared fields.
    const uint64_t chunks = in.count(8 + 2 * 16 + 3 * 4 + 3 * 8 + 4);
    for (uint64_t c = 0; c < chunks; ++c) {
        ChunkState chunk;
        chunk.start = in.i32();
        chunk.length = in.i32();
        chunk.h = in.array();
        chunk.pre_mix = in.array();
        chunk.shared.topk_idxs = in.optional();
        chunk.shared.cand_blocks = in.optional();
        chunk.shared.cand_mask = in.optional();
        chunk.shared.topk_by_row = in.arrays();
        chunk.shared.cand_blocks_by_row = in.arrays();
        chunk.shared.cand_by_row = in.arrays();
        chunk.shared.swa_valid_start = in.i32();
        if (chunk.start < 0 || chunk.length <= 0 || uint64_t(chunk.start) + uint64_t(chunk.length) > state.tokens.size()) {
            throw std::runtime_error("calibration state chunk lies outside its window");
        }
        state.chunks.push_back(std::move(chunk));
    }
    state.pools.resize(in.count(4 + 2 * 8));
    for (auto& pool : state.pools) {
        pool.rows = in.i32();
        pool.main = in.blob();
        pool.index = in.blob();
        if (pool.rows < 0) {
            throw std::runtime_error("calibration state pool has negative rows");
        }
    }
    if (in.left() != 0) {
        throw std::runtime_error(path + " has bytes after the calibration state");
    }
    return state;
}

Model subset(const Model& source, const std::vector<std::string>& prefixes, int layer) {
    const auto& from = source.weights;
    if (from.oqh) {
        throw std::invalid_argument("layer subsets of rotated expert banks are not supported");
    }
    Weights weights;
    for (const auto& [name, tensor] : from.tensors) {
        for (const auto& prefix : prefixes) {
            if (name.starts_with(prefix)) {
                weights.tensors.emplace(name, tensor);
                break;
            }
        }
    }
    weights.overrides = from.overrides;
    weights.defaults = from.defaults;
    weights.modes = from.modes;
    weights.iq4_nl = from.iq4_nl;
    weights.default_mode = from.default_mode;
    weights.pair_exact_four = from.pair_exact_four;
    weights.has_fast_hot_weights = from.has_fast_hot_weights;
    Model model(source.config, std::move(weights), source.prefix);
    if (layer >= 0) {
        if (const auto policy = source.woa8_policy(layer)) {
            model.set_woa8_policy(layer, *policy);
        }
    }
    return model;
}

ExpertGrams expert_grams(const HessianTap& tap, int experts) {
    if (!tap.x_ffn || !tap.indices || !tap.weighted_act || !tap.expert_ids) {
        throw std::invalid_argument("the Hessian tap is incomplete");
    }
    auto indices = mx::astype(*tap.indices, mx::int32);
    auto ids = mx::astype(*tap.expert_ids, mx::int32);
    mx::eval(indices, ids);
    const int n = indices.shape(0);
    const int top_k = indices.shape(1);
    const int32_t* routed = indices.data<int32_t>();
    const int32_t* sorted = ids.data<int32_t>();
    auto x = mx::astype(*tap.x_ffn, mx::float32);
    auto y = mx::astype(*tap.weighted_act, mx::float32);
    const int hidden = x.shape(1);
    const int inter = y.shape(1);
    ExpertGrams grams;
    grams.samples.assign(experts, 0);
    std::vector<std::vector<int32_t>> rows(experts);
    for (int r = 0; r < n; ++r) {
        for (int k = 0; k < top_k; ++k) {
            const int e = routed[r * top_k + k];
            if (e < 0 || e >= experts) {
                throw std::out_of_range("routed expert out of range");
            }
            rows[e].push_back(r);
        }
    }
    int start = 0;
    for (int e = 0; e < experts; ++e) {
        const int count = int(rows[e].size());
        grams.samples[e] = count;
        for (int i = start; i < start + count; ++i) {
            if (i >= n * top_k || sorted[i] != e) {
                throw std::runtime_error("weighted activations are not grouped by routed expert");
            }
        }
        if (count == 0) {
            grams.h_in.push_back(mx::zeros({hidden, hidden}, mx::float32));
            grams.h_mid.push_back(mx::zeros({inter, inter}, mx::float32));
            continue;
        }
        auto xe = mx::take(x, mx::array(rows[e].data(), {count}, mx::int32), 0);
        auto ye = mx::slice(y, {start, 0}, {start + count, inter});
        grams.h_in.push_back(mx::matmul(mx::transpose(xe), xe));
        grams.h_mid.push_back(mx::matmul(mx::transpose(ye), ye));
        start += count;
    }
    mx::eval(grams.h_in);
    mx::eval(grams.h_mid);
    return grams;
}

GramGroup gram_group(const Config& cfg, int first, int count) {
    if (first < 0 || count <= 0 || first + count > cfg.moe_experts) {
        throw std::invalid_argument("expert group out of range");
    }
    GramGroup group;
    group.first = first;
    group.count = count;
    group.h_in = mx::zeros({count, cfg.hidden_size, cfg.hidden_size}, mx::float32);
    group.h_mid = mx::zeros({count, cfg.moe_inter_dim, cfg.moe_inter_dim}, mx::float32);
    group.samples.assign(size_t(count), 0);
    mx::eval(group.h_in, group.h_mid);
    return group;
}

void accumulate(GramGroup& group, const HessianTap& tap) {
    if (!tap.x_ffn || !tap.indices || !tap.weighted_act || !tap.expert_ids) {
        throw std::invalid_argument("the Hessian tap is incomplete");
    }
    auto indices = mx::astype(*tap.indices, mx::int32);
    auto ids = mx::astype(*tap.expert_ids, mx::int32);
    mx::eval(indices, ids);
    const int n = indices.shape(0);
    const int top_k = indices.shape(1);
    const int32_t* routed = indices.data<int32_t>();
    const int32_t* sorted = ids.data<int32_t>();
    // Rows of x and of the weighted activations for each expert of the group. A padded slot
    // points at an appended zero row.
    std::vector<std::vector<int32_t>> x_rows(size_t(group.count));
    for (int r = 0; r < n; ++r) {
        for (int k = 0; k < top_k; ++k) {
            const int e = routed[r * top_k + k] - group.first;
            if (e >= 0 && e < group.count) {
                x_rows[size_t(e)].push_back(r);
            }
        }
    }
    std::vector<std::vector<int32_t>> act_rows(size_t(group.count));
    for (int i = 0; i < n * top_k; ++i) {
        const int e = sorted[i] - group.first;
        if (i > 0 && sorted[i] < sorted[i - 1]) {
            throw std::runtime_error("weighted activations are not grouped by routed expert");
        }
        if (e >= 0 && e < group.count) {
            act_rows[size_t(e)].push_back(i);
        }
    }
    size_t widest = 0;
    for (int e = 0; e < group.count; ++e) {
        if (x_rows[size_t(e)].size() != act_rows[size_t(e)].size()) {
            throw std::runtime_error("routes and weighted activations disagree");
        }
        widest = std::max(widest, x_rows[size_t(e)].size());
        group.samples[size_t(e)] += int64_t(x_rows[size_t(e)].size());
    }
    if (widest == 0) {
        return;
    }
    const int width = int(widest);
    std::vector<int32_t> x_index(size_t(group.count) * widest, n);
    std::vector<int32_t> act_index(size_t(group.count) * widest, n * top_k);
    for (int e = 0; e < group.count; ++e) {
        std::copy(x_rows[size_t(e)].begin(), x_rows[size_t(e)].end(), x_index.begin() + size_t(e) * widest);
        std::copy(act_rows[size_t(e)].begin(), act_rows[size_t(e)].end(), act_index.begin() + size_t(e) * widest);
    }
    const auto padded = [](const Array& rows) {
        auto f = mx::astype(rows, mx::float32);
        return mx::concatenate({f, mx::zeros({1, f.shape(1)}, mx::float32)}, 0);
    };
    auto x = mx::take(padded(*tap.x_ffn), mx::array(x_index.data(), {group.count, width}, mx::int32), 0);
    auto y = mx::take(padded(*tap.weighted_act), mx::array(act_index.data(), {group.count, width}, mx::int32), 0);
    group.h_in = mx::add(group.h_in, mx::matmul(mx::transpose(x, {0, 2, 1}), x));
    group.h_mid = mx::add(group.h_mid, mx::matmul(mx::transpose(y, {0, 2, 1}), y));
    mx::eval(group.h_in, group.h_mid);
}

void gram_pass(const Model& model, int layer, CalibWindowState& state, const EngramForChunk& engram,
               vf::precision::Plan plan, GramGroup& group) {
    std::vector<HessianTap> taps(state.chunks.size());
    for (auto& tap : taps) {
        tap.pass_a_only = true;
    }
    run_layer(model, layer, state, engram, plan, [&](size_t c) { return &taps[c]; });
    for (auto& tap : taps) {
        accumulate(group, tap);
        tap = HessianTap{};
    }
}

namespace {

namespace gq = vf::dsv41_gptq;

// FP32 [count, rows, cols] of experts [first, first + count) of the bank `prefix`.
Array dequantize_bank(const Weights& weights, const std::string& prefix, int first, int count) {
    const auto& weight = weights.get(prefix + ".weight");
    const auto slice = [&](const Array& a) {
        auto start = mx::Shape(size_t(a.ndim()), 0);
        auto stop = a.shape();
        start[0] = first;
        stop[0] = first + count;
        return mx::slice(a, start, stop);
    };
    if (weight.dtype() == mx::float32 || weight.dtype() == mx::bfloat16 || weight.dtype() == mx::float16) {
        return mx::astype(slice(weight), mx::float32);
    }
    const auto quant = weights.quant(prefix);
    std::optional<Array> biases;
    if (auto b = weights.biases(prefix)) {
        biases = slice(*b);
    }
    return mx::dequantize(slice(weight), slice(weights.get(prefix + ".scales")), biases, quant.group_size, quant.bits,
                          mode_name(weights.mode(prefix)), std::nullopt, mx::float32);
}

// Matrices [first, first + count) of `count` row-major [d, d] FP32 matrices at `data`.
std::vector<float> matrices(const float* data, int d, int first, int count) {
    const size_t size = size_t(d) * size_t(d);
    return std::vector<float>(data + size_t(first) * size, data + size_t(first + count) * size);
}

struct BatchFactors {
    gq::Prepared gate_up;
    gq::Prepared down;
};

void add(LayerQuant& out, const std::string& name, const gq::Part& part, int first_row, int rows) {
    const int batch = part.packed.shape(0);
    const auto rows_of = [&](const Array& a) {
        return mx::slice(a, {0, first_row - part.first_row, 0}, {batch, first_row - part.first_row + rows, a.shape(2)});
    };
    out.parts[name + ".weight"].push_back(mx::contiguous(rows_of(part.packed)));
    out.parts[name + ".scales"].push_back(mx::contiguous(rows_of(part.scales)));
    out.parts[name + ".biases"].push_back(mx::contiguous(rows_of(part.biases)));
}

}  // namespace

void set_layer_oqh(const Model& model, int layer, LayerQuant& out, int gu_block, std::span<const uint32_t> gu_words,
                   int down_block, std::span<const uint32_t> down_words) {
    const std::string ep = model.layer_key(layer) + ".ffn.experts";
    auto topology = std::make_shared<oqh::Topology>();
    topology->add(ep + ".w1", gu_block, model.config.hidden_size, gu_words.data(), gu_words.size());
    topology->add(ep + ".w3", gu_block, model.config.hidden_size, gu_words.data(), gu_words.size());
    topology->add(ep + ".w2", down_block, model.config.moe_inter_dim, down_words.data(), down_words.size());
    const auto* bank = topology->find(ep);
    if (!bank || bank->gate != bank->up || !bank->down) {
        throw std::logic_error("gate and up of a rotated layer must share one mask");
    }
    // The rotation kernel of each block size must match the host transform, as the load of
    // the result checks, before hours of calibration depend on it.
    static std::array<bool, 3> checked{};
    for (const auto* mask : {bank->gate.get(), bank->down.get()}) {
        auto& done = checked[mask->block == 256 ? 2 : mask->block == 128 ? 1 : 0];
        if (!done) {
            if (!oqh::self_check(*mask)) {
                throw std::runtime_error("the rotation kernel differs from the host transform");
            }
            done = true;
        }
    }
    out.oqh = std::move(topology);
}

Array rotate_gram(const Array& h, const oqh::Mask& mask) {
    auto r = oqh::fwht(mx::transpose(oqh::fwht(h, mask), {0, 2, 1}), mask);
    // The two rotations round differently on each side: average the halves.
    return mx::multiply(mx::add(r, mx::transpose(r, {0, 2, 1})), Array(0.5f));
}

void solve_group(const Model& model, int layer, const GramGroup& group, LayerQuant& out, int batch) {
    const Config& cfg = model.config;
    const int inter = cfg.moe_inter_dim;
    const int hidden = cfg.hidden_size;
    if (batch <= 0) {
        throw std::invalid_argument("GPTQ batch must be positive");
    }
    if (model.weights.rotation(model.layer_key(layer) + ".ffn.experts")) {
        throw std::invalid_argument("rotated expert banks cannot be calibrated");
    }
    const std::string ep = model.layer_key(layer) + ".ffn.experts";
    const oqh::Bank* rotation = out.oqh ? out.oqh->find(ep) : nullptr;
    const int batches = (group.count + batch - 1) / batch;
    // The worker thread reads host memory only: a thread that calls MLX gets a stream of its
    // own, so all MLX work stays on this thread.
    const auto h_in = mx::contiguous(group.h_in);
    const auto h_mid = mx::contiguous(group.h_mid);
    mx::eval(h_in, h_mid);
    const float* in = h_in.data<float>();
    const float* mid = h_mid.data<float>();
    // The Gram matrices of batch k in the solve basis, on the host. A rotated layer rotates
    // one batch at a time on this thread, so the group never holds a second rotated copy.
    const auto host_batch = [&](int k) {
        const int first = k * batch;
        const int count = std::min(batch, group.count - first);
        if (!rotation) {
            return std::pair{matrices(in, hidden, first, count), matrices(mid, inter, first, count)};
        }
        const auto rotated = [&](const Array& h, int d, const oqh::Mask& mask) {
            auto r = mx::contiguous(rotate_gram(mx::slice(h, {first, 0, 0}, {first + count, d, d}), mask));
            mx::eval(r);
            return std::vector<float>(r.data<float>(), r.data<float>() + r.size());
        };
        return std::pair{rotated(h_in, hidden, *rotation->gate), rotated(h_mid, inter, *rotation->down)};
    };
    const auto prepare = [&](int k, std::vector<float> h1, std::vector<float> h2) {
        const int first = k * batch;
        const int count = std::min(batch, group.count - first);
        const std::vector<int64_t> samples(group.samples.begin() + first, group.samples.begin() + first + count);
        return BatchFactors{gq::prepare(h1, count, hidden, samples, false), gq::prepare(h2, count, inter, samples, true)};
    };
    const auto launch = [&](int k) {
        auto [h1, h2] = host_batch(k);
        return std::async(std::launch::async, prepare, k, std::move(h1), std::move(h2));
    };
    // Factors of batch k + 1 run on a CPU thread while the GPU sweeps batch k.
    std::future<BatchFactors> next = launch(0);
    for (int k = 0; k < batches; ++k) {
        BatchFactors factors = next.get();
        if (k + 1 < batches) {
            next = launch(k + 1);
        }
        const int first = group.first + k * batch;
        const int count = std::min(batch, group.count - k * batch);
        auto w1 = dequantize_bank(model.weights, ep + ".w1", first, count);
        auto w3 = dequantize_bank(model.weights, ep + ".w3", first, count);
        auto w2 = dequantize_bank(model.weights, ep + ".w2", first, count);
        if (rotation) {
            // The rotated weights W R meet the rotated inputs x R of the forward.
            w1 = oqh::fwht(w1, *rotation->gate);
            w3 = oqh::fwht(w3, *rotation->up);
            w2 = oqh::fwht(w2, *rotation->down);
        }
        // Gate and up in one sweep: w1 and w3 at 2 bits, then w1 and w3 at 3 bits.
        auto gate_up = mx::concatenate({w1, w3, w1, w3}, 1);
        const auto gu = gq::solve(gate_up, factors.gate_up, gq::Options{2 * inter, 2, 3, false, true, false});
        add(out, "gu2/w1", gu.parts[0], 0, inter);
        add(out, "gu2/w3", gu.parts[0], inter, inter);
        add(out, "gu3/w1", gu.parts[1], 2 * inter, inter);
        add(out, "gu3/w3", gu.parts[1], 3 * inter, inter);
        const auto down = gq::solve(w2, factors.down, gq::Options{0, 3, 3, true, true, false});
        add(out, "base/w2", down.parts[0], 0, hidden);
        for (auto path : factors.gate_up.factor.paths) {
            ++out.paths[size_t(path)];
        }
        for (auto path : factors.down.factor.paths) {
            ++out.paths[3 + size_t(path)];
        }
        for (auto& [name, parts] : out.parts) {
            mx::eval(parts.back());
        }
    }
}

void finish(LayerQuant& quant) {
    for (auto& [name, parts] : quant.parts) {
        auto joined = parts.size() == 1 ? parts[0] : mx::concatenate(parts, 0);
        joined = mx::contiguous(joined);
        mx::eval(joined);
        quant.tensors.insert_or_assign(name, std::move(joined));
    }
    quant.parts.clear();
}

namespace {

// The FFN weights of `layer` with the routed experts of one candidate: gate and up from
// `variant`, down from `base`.
Weights candidate(const Model& model, int layer, const LayerQuant& quant, const std::string& variant) {
    const std::string fp = model.layer_key(layer) + ".ffn.";
    const std::string ep = fp + "experts";
    Weights weights;
    for (const auto& [name, tensor] : model.weights.tensors) {
        if (name.starts_with(fp) && !name.starts_with(ep + ".")) {
            weights.tensors.emplace(name, tensor);
        }
    }
    weights.overrides = model.weights.overrides;
    weights.modes = model.weights.modes;
    weights.defaults = model.weights.defaults;
    weights.default_mode = model.weights.default_mode;
    if (quant.oqh) {
        weights.oqh = std::make_unique<oqh::Topology>(*quant.oqh);
    }
    for (const auto& [projection, from, bits] :
         {std::tuple{"w1", variant, variant == "gu2" ? 2 : 3}, std::tuple{"w3", variant, variant == "gu2" ? 2 : 3},
          std::tuple{"w2", std::string("base"), 3}}) {
        const std::string prefix = ep + "." + projection;
        for (const char* part : {"weight", "scales", "biases"}) {
            weights.tensors.insert_or_assign(prefix + "." + part,
                                             quant.tensors.at(from + "/" + projection + "." + part));
        }
        weights.overrides.insert_or_assign(prefix, Quant{gq::group_size, bits});
        weights.modes.insert_or_assign(prefix, QuantMode::affine);
    }
    return weights;
}

double squared_error(const Array& a, const Array& b) {
    auto d = mx::subtract(mx::astype(a, mx::float32), mx::astype(b, mx::float32));
    return double(mx::sum(mx::multiply(d, d)).item<float>());
}

}  // namespace

void advance(const Model& model, int layer, CalibWindowState& state, const EngramForChunk& engram,
             vf::precision::Plan plan, const LayerQuant* quant, DeltaSums* delta) {
    if (!delta) {
        run_layer(model, layer, state, engram, plan);
        return;
    }
    if (!quant || quant->tensors.empty()) {
        throw std::invalid_argument("the candidate comparison needs the finished layer codes");
    }
    std::vector<HessianTap> taps(state.chunks.size());
    run_layer(model, layer, state, engram, plan, [&](size_t c) { return &taps[c]; });
    const Config& cfg = model.config;
    const auto gu2 = candidate(model, layer, *quant, "gu2");
    const auto gu3 = candidate(model, layer, *quant, "gu3");
    const std::string fp = model.layer_key(layer) + ".ffn";
    for (auto& tap : taps) {
        const int n = tap.x_ffn->shape(0);
        GateSelection sel{*tap.indices, *tap.route_weights};
        auto teacher = moe_forward_routed(*tap.x_ffn, sel, model.weights, fp, cfg, false, n);
        auto y2 = moe_forward_routed(*tap.x_ffn, sel, gu2, fp, cfg, false, n);
        auto y3 = moe_forward_routed(*tap.x_ffn, sel, gu3, fp, cfg, false, n);
        mx::eval(teacher, y2, y3);
        delta->gu2 += squared_error(y2, teacher);
        delta->gu3 += squared_error(y3, teacher);
        delta->values += int64_t(teacher.size());
        tap = HessianTap{};
    }
}

namespace {

void put_u32(std::vector<uint8_t>& out, uint32_t v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + 4);
}

void put_f32(std::vector<uint8_t>& out, float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    put_u32(out, bits);
}

Array log_probs(const Model& model, const ChunkState& chunk) {
    auto logits = mx::astype(forward_readout(model, chunk.h, chunk.pre_mix), mx::float32);
    return mx::subtract(logits, mx::logsumexp(logits, -1, true));
}

}  // namespace

std::vector<uint8_t> top_records(const Model& model, const CalibWindowState& state) {
    if (state.next_layer != model.config.num_layers) {
        throw std::logic_error("the readout needs every layer to have run");
    }
    if (model.config.vocab_size <= kTopTokens) {
        throw std::invalid_argument("the vocabulary is not larger than the top tokens kept");
    }
    std::vector<uint8_t> out;
    for (const auto& chunk : state.chunks) {
        auto logp = log_probs(model, chunk);
        auto order = mx::argsort(mx::negative(logp), -1);
        auto sorted = mx::take_along_axis(logp, order, -1);
        const int rows = logp.shape(0);
        const int vocab = logp.shape(1);
        auto top_ids = mx::astype(mx::slice(order, {0, 0}, {rows, kTopTokens}), mx::uint32);
        auto top = mx::slice(sorted, {0, 0}, {rows, kTopTokens});
        auto tail = mx::slice(sorted, {0, kTopTokens}, {rows, vocab});
        auto p = mx::exp(tail);
        auto tail_prob = mx::sum(p, -1);
        auto tail_neg_ent = mx::sum(mx::multiply(p, tail), -1);
        top_ids = mx::contiguous(top_ids);
        top = mx::contiguous(top);
        mx::eval(top_ids, top, tail_prob, tail_neg_ent);
        const auto* ids = top_ids.data<uint32_t>();
        const auto* lp = top.data<float>();
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < kTopTokens; ++k) {
                put_u32(out, ids[size_t(r) * kTopTokens + k]);
            }
            for (int k = 0; k < kTopTokens; ++k) {
                put_f32(out, lp[size_t(r) * kTopTokens + k]);
            }
            put_f32(out, tail_prob.data<float>()[r]);
            put_f32(out, tail_neg_ent.data<float>()[r]);
        }
    }
    return out;
}

void score_log_probs(const Array& logq, std::span<const uint8_t> teacher, StudentScores& out) {
    if (logq.ndim() != 2) {
        throw std::invalid_argument("student log probabilities must be [rows, vocab]");
    }
    const int rows = logq.shape(0);
    const int vocab = logq.shape(1);
    if (teacher.size() != size_t(rows) * kTopRecordBytes) {
        throw std::invalid_argument("teacher records do not match the rows");
    }
    std::vector<int32_t> ids(size_t(rows) * kTopTokens);
    std::vector<uint8_t> top_mask(size_t(rows) * size_t(vocab), 0);
    for (int r = 0; r < rows; ++r) {
        const uint8_t* rec = teacher.data() + size_t(r) * kTopRecordBytes;
        for (int k = 0; k < kTopTokens; ++k) {
            uint32_t id;
            std::memcpy(&id, rec + 4 * k, 4);
            if (id >= uint32_t(vocab)) {
                throw std::invalid_argument("teacher token id out of range");
            }
            ids[size_t(r) * kTopTokens + k] = int32_t(id);
            top_mask[size_t(r) * vocab + id] = 1;
        }
    }
    auto mask = mx::array(reinterpret_cast<const bool*>(top_mask.data()), {rows, vocab}, mx::bool_);
    auto q_top = mx::take_along_axis(logq, mx::array(ids.data(), {rows, kTopTokens}, mx::int32), -1);
    // The tail stays in the log domain: its probability can be below the FP32 range.
    const auto minus_inf = mx::array(-std::numeric_limits<float>::infinity());
    auto log_q_tail = mx::logsumexp(mx::where(mask, minus_inf, logq), -1);
    auto q_min = mx::min(mx::where(mask, mx::array(std::numeric_limits<float>::infinity()), logq), -1);
    auto student_top = mx::astype(mx::slice(mx::argsort(mx::negative(logq), -1), {0, 0}, {rows, 5}), mx::int32);
    q_top = mx::contiguous(q_top);
    student_top = mx::contiguous(student_top);
    mx::eval(q_top, log_q_tail, q_min, student_top);
    for (int r = 0; r < rows; ++r) {
        const uint8_t* rec = teacher.data() + size_t(r) * kTopRecordBytes;
        float lp[kTopTokens];
        std::memcpy(lp, rec + 4 * kTopTokens, sizeof(lp));
        float tail_prob, tail_neg_ent;
        std::memcpy(&tail_prob, rec + 8 * kTopTokens, 4);
        std::memcpy(&tail_neg_ent, rec + 8 * kTopTokens + 4, 4);
        double top_terms = 0;
        for (int k = 0; k < kTopTokens; ++k) {
            const double p = std::exp(double(lp[k]));
            top_terms += p * (double(lp[k]) - double(q_top.data<float>()[size_t(r) * kTopTokens + k]));
        }
        const double pt = tail_prob;
        const double log_qt = log_q_tail.data<float>()[r];
        const double tail_bucket = pt > 0 ? pt * (std::log(pt) - log_qt) : 0.0;
        const double tail_upper = pt > 0 ? double(tail_neg_ent) - pt * double(q_min.data<float>()[r]) : 0.0;
        // Rounding can push the divergence of two nearly equal rows just below zero.
        out.bucket += std::max(0.0, top_terms + tail_bucket);
        out.upper += std::max(0.0, top_terms + tail_upper);
        const int32_t* st = student_top.data<int32_t>() + size_t(r) * 5;
        const int32_t* tt = ids.data() + size_t(r) * kTopTokens;
        out.top1 += st[0] == tt[0];
        for (int i = 0; i < 5; ++i) {
            for (int j = 0; j < 5; ++j) {
                out.top5 += tt[i] == st[j];
            }
        }
        ++out.rows;
    }
}

void score(const Model& model, const CalibWindowState& state, std::span<const uint8_t> teacher, StudentScores& out) {
    if (state.next_layer != model.config.num_layers) {
        throw std::logic_error("the readout needs every layer to have run");
    }
    size_t total_rows = 0;
    for (const auto& chunk : state.chunks) {
        total_rows += size_t(chunk.length);
    }
    if (teacher.size() != total_rows * kTopRecordBytes) {
        throw std::invalid_argument("teacher records do not match the window");
    }
    size_t record = 0;
    for (const auto& chunk : state.chunks) {
        const size_t bytes = size_t(chunk.length) * kTopRecordBytes;
        score_log_probs(log_probs(model, chunk), teacher.subspan(record, bytes), out);
        record += bytes;
    }
}

}  // namespace vf::dsv41::calib
