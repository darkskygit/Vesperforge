// Layer by layer teacher forward of DeepSeek-V4.1 for calibration. See deepseek41_calib.hpp.

#include "deepseek41_calib.hpp"

#include <cstring>
#include <fstream>
#include <stdexcept>

namespace vf::dsv41::calib {
namespace {

constexpr char kMagic[8] = {'V', 'F', 'D', 'S', 'C', 'A', 'L', '1'};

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

class Writer {
public:
    explicit Writer(const std::string& path) : out_(path, std::ios::binary | std::ios::trunc) {
        if (!out_) {
            throw std::runtime_error("cannot write calibration state " + path);
        }
    }
    void bytes(const void* data, size_t size) {
        out_.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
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
    void finish() {
        out_.flush();
        if (!out_) {
            throw std::runtime_error("short write of calibration state");
        }
    }

private:
    std::ofstream out_;
};

class Reader {
public:
    explicit Reader(const std::string& path) : in_(path, std::ios::binary) {
        if (!in_) {
            throw std::runtime_error("cannot read calibration state " + path);
        }
    }
    void bytes(void* data, size_t size) {
        in_.read(static_cast<char*>(data), static_cast<std::streamsize>(size));
        if (!in_) {
            throw std::runtime_error("truncated calibration state");
        }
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
        size_t elements = 1;
        for (auto& dim : shape) {
            dim = i32();
            if (dim < 0) {
                throw std::runtime_error("calibration state array has a negative dimension");
            }
            elements *= size_t(dim);
        }
        const uint64_t size = u64();
        if (size != elements * mx::size_of(dtype)) {
            throw std::runtime_error("calibration state array size does not match its shape");
        }
        auto buffer = mx::allocator::malloc(std::max<size_t>(size, 1));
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
        const uint64_t count = u64();
        if (count > (uint64_t(1) << 24)) {
            throw std::runtime_error("calibration state array list too long");
        }
        std::vector<Array> list;
        list.reserve(count);
        for (uint64_t i = 0; i < count; ++i) {
            list.push_back(array());
        }
        return list;
    }
    std::vector<uint8_t> blob() {
        const uint64_t size = u64();
        if (size > (uint64_t(1) << 40)) {
            throw std::runtime_error("calibration state blob too large");
        }
        std::vector<uint8_t> out(size);
        bytes(out.data(), size);
        return out;
    }

private:
    std::ifstream in_;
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
        auto [h, pre_mix] = forward_prefill_layer(model, layer, chunk.h, chunk.pre_mix, session, next.shared,
                                                  engram ? engram(c) : nullptr, plan, chunk_tap);
        next.h = std::move(h);
        next.pre_mix = std::move(pre_mix);
        eval_chunk(next, session);
        if (chunk_tap) {
            std::vector<Array> taps;
            for (const auto* a : {&chunk_tap->x_ffn, &chunk_tap->indices, &chunk_tap->weighted_act,
                                  &chunk_tap->expert_ids}) {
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
    out.finish();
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
    state.tokens.resize(in.u64());
    in.bytes(state.tokens.data(), state.tokens.size() * sizeof(int32_t));
    const uint64_t chunks = in.u64();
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
        state.chunks.push_back(std::move(chunk));
    }
    state.pools.resize(in.u64());
    for (auto& pool : state.pools) {
        pool.rows = in.i32();
        pool.main = in.blob();
        pool.index = in.blob();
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

}  // namespace vf::dsv41::calib
