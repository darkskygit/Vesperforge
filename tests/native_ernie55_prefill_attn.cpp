// Synthetic parity for ERNIE 5.5 paged attention.
#include "ernie55_attn.hpp"
#include "ernie55_prefill_attn.hpp"

#include <cstdio>
#include <limits>

namespace {

namespace e = vf::ernie55;
namespace mx = mlx::core;
using mx::array;

array random(const mx::Shape& shape, uint64_t seed) {
    return mx::random::normal(shape, mx::bfloat16, 0.0f, 0.3f, mx::random::key(seed));
}

e::PagedBf16Pool pages(int rows, int page_rows, int dim, bool poison = false) {
    e::PagedBf16Pool pool(dim, page_rows, ((rows + page_rows - 1) / page_rows) * page_rows);
    for (int i = 0; i < rows; i += page_rows) {
        const int live = std::min(page_rows, rows - i);
        auto page = random({live, dim}, 100 + i);
        if (poison && live < page_rows) {
            auto tail = mx::full({page_rows - live, dim}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
            page = mx::concatenate({page, tail}, 0);
        }
        mx::eval(page);
        pool.append(page);
    }
    if (poison) pool.truncate(rows);
    std::vector<array> roots;
    pool.collect_roots(roots);
    mx::eval(roots);
    mx::synchronize();
    return pool;
}

struct Case {
    bool mla;
    int seq, start, ratio, window, base;
    float scale;
    e::PagedBf16Pool pool;
    array q, rope, sink, swa, selected;
};

Case make_case(bool mla, int seq, int start, int page_rows, int width, int heads = 64) {
    const int ratio = mla ? 1 : 128;
    const int base = std::max(0, start - 127);
    auto pool = pages((start + seq) / ratio, page_rows, mla ? 576 : 512);
    std::vector<int> ids(seq * width);
    for (int t = 0; t < seq && width > 0; ++t) {
        const int pos = start + t;
        for (int k = 0; k < width; ++k) {
            const int old = std::max(1, pos - 127);
            ids[t * width + k] = k >= width - 128 ? pos - (width - 1 - k)
                : (k * 65537 + t * 997) % old;
        }
        if (width < 2176) {
            ids[t * width] = -1;
            ids[t * width + 1] = pos + 1;
        }
    }
    Case c{mla, seq, start, ratio, 128, base, 1.0f / std::sqrt(mla ? 256.0f : 512.0f),
        std::move(pool), random({seq, heads, 512}, 1), random({seq, heads, 64}, 2),
        mx::astype(random({heads}, 3), mx::float32), random({start + seq - base, 512}, 4),
        width ? array(ids.data(), {seq, width}, mx::int32) : mx::zeros({1, 0}, mx::int32)};
    mx::eval(c.q, c.rope, c.sink, c.swa, c.selected);
    return c;
}

// Reference for the feaffbf0 attention equations: completed global rows, inclusive
// causal SWA or selected latent rows, and an extra zero-value softmax sink.
array reference(const Case& c) {
    const int length = c.pool.length();
    const auto prefix = c.pool.read_prefix_eval(length);
    const auto kv = c.mla ? prefix : mx::concatenate({prefix, c.swa}, 0);
    const int selected = c.selected.shape(1);
    const int width = c.mla ? (selected ? selected : length) : length + c.window;
    std::vector<int> ids(c.seq * width, -1);
    for (int t = 0; t < c.seq; ++t) {
        const int pos = c.start + t;
        for (int i = 0; i < width; ++i) {
            int id = i;
            if (c.mla) {
                if (selected) id = c.selected.data<int>()[t * selected + i];
                if (id > pos || id >= length) id = -1;
            } else if (i < length) {
                if (id >= (pos + 1) / c.ratio) id = -1;
            } else {
                const int token = pos - (width - i - 1);
                id = token >= 0 ? length + token - c.base : -1;
            }
            ids[t * width + i] = id;
        }
    }
    const auto idx = array(ids.data(), {c.seq, width}, mx::int32);
    const auto keys = mx::astype(mx::take(kv, mx::maximum(idx, array(0)), 0), mx::float32);
    const auto q = mx::astype(c.mla ? mx::concatenate({c.q, c.rope}, 2) : c.q, mx::float32);
    const auto logits = mx::where(mx::expand_dims(idx >= array(0), 1),
        mx::matmul(q, mx::transpose(keys, {0, 2, 1})) * array(c.scale), array(-INFINITY));
    const auto sink = mx::broadcast_to(mx::reshape(c.sink, {1, c.q.shape(1), 1}), {c.seq, c.q.shape(1), 1});
    const auto prob = mx::softmax(mx::concatenate({logits, sink}, 2), -1, true);
    return mx::astype(mx::matmul(mx::slice(prob, {0, 0, 0}, logits.shape()),
        mx::slice(keys, {0, 0, 0}, {c.seq, width, 512})), mx::bfloat16);
}

array candidate(const Case& c) {
    if (mx::metal::is_nax_available()) {
        return c.mla ? e::mla_prefill_attention(c.q, c.rope, c.sink, c.pool, c.selected,
                                               c.start, c.scale, c.selected.shape(1) == 0)
                     : e::hca_prefill_attention(c.q, c.sink, c.pool, c.swa,
                                               c.start, c.ratio, c.window, c.base);
    }
    // Exercise the MPP kernel through Metal emulation on supported pre-NAX GPUs.
    return e::prefill_detail::run(c.q, c.rope, c.sink, c.swa, c.selected, c.pool,
        c.start, c.ratio, c.window, c.base, 0, c.scale, c.mla, c.selected.shape(1));
}

void parity(const Case& c) {
    const auto expected = mx::astype(reference(c), mx::float32);
    const auto actual = mx::astype(candidate(c), mx::float32);
    const auto error = actual - expected;
    const auto max_abs = mx::max(mx::abs(error));
    const auto rel_rms = mx::sqrt(mx::sum(mx::square(error)) / mx::sum(mx::square(expected)));
    mx::eval(max_abs, rel_rms);
    const float abs = max_abs.item<float>(), rel = rel_rms.item<float>();
    std::printf("%s seq=%d start=%d keys=%d max_abs=%.7g rel_rms=%.7g\n",
                c.mla ? "MLA" : "HCA", c.seq, c.start, c.pool.length(), abs, rel);
    if (!(abs <= 0.002f && rel <= 0.005f)) throw std::runtime_error("attention parity");
}

void poisoned_tails() {
    for (bool mla : {false, true}) {
        auto c = make_case(mla, 16, 128 * 64, 128, 0, 16);
        for (int step = 1; step <= 64; ++step) {
            c.pool = pages(step, 128, mla ? 576 : 512, true);
            const auto finite = mx::all(mx::isfinite(candidate(c)));
            mx::eval(finite);
            if (!finite.item<bool>()) throw std::runtime_error("masked Metal tile consumed a poisoned KV row");
        }
        std::printf("%s poisoned tails 1 through 64 are finite\n", mla ? "MLA" : "HCA");
    }
}

void empty_attention_and_negative_infinity_sink() {
    auto c = make_case(true, 16, 127, 64, 0, 16);
    c.sink = mx::full({16}, -INFINITY, mx::float32);
    c.selected = mx::full({c.seq, 32}, -1, mx::int32);
    const auto zero = mx::all(candidate(c) == array(0));
    mx::eval(zero);
    if (!zero.item<bool>()) throw std::runtime_error("fully masked attention must return zero");
    c.selected = mx::concatenate({c.selected, mx::zeros({c.seq, 1}, mx::int32)}, 1);
    mx::eval(c.selected);
    parity(c);
}

} // namespace

int main() {
    try {
        mx::set_default_device(mx::Device::gpu);
        for (int seq : {16, 32, 33, 64, 128, 256}) {
            parity(make_case(false, seq, 128 * 34 - 15, 32, 0));
            parity(make_case(true, seq, 127, 64, 137));
        }
        parity(make_case(true, 33, 15 * 64 - 1, 64, 0));
        parity(make_case(true, 33, 15 * 64 - 1, 64, 137));
        parity(make_case(true, 16, 200000 - 16, 4096, 2176));
        auto partial_heads = make_case(false, 16, 17, 128, 0, 3);
        partial_heads.sink = mx::astype(partial_heads.sink, mx::bfloat16);
        parity(partial_heads);
        const auto empty = candidate(make_case(false, 0, 17, 128, 0, 3));
        if (empty.shape() != mx::Shape{0, 3, 512} || empty.dtype() != mx::bfloat16)
            throw std::runtime_error("empty prefill must preserve the output shape and dtype");
        poisoned_tails();
        empty_attention_and_negative_infinity_sink();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
