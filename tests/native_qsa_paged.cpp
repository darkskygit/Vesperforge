// Synthetic snapshot and QSA parity on CPU and Metal.
//
// c++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" native/deepseek41.cpp native/bailing.cpp \
//   native/inkling2.cpp native/ernie55.cpp tests/native_qsa_paged.cpp -L"$MLX_ROOT/lib" \
//   -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -framework Foundation -framework Metal \
//   -o target/native_qsa_paged

#include "text.cpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <unordered_set>
#include <vector>

const mlx::core::array& vf_vision_embedding_array(const void*) {
    throw std::logic_error("no vision embeddings in this test");
}

namespace {

namespace mx = mlx::core;
namespace paged = vf::qsa_paged;
namespace snapshot = vf::snapshot;
using vf::Array;

constexpr int length = 2304;
constexpr int layers = 2;
constexpr int cells_per_block = layers * paged::pages_per_block;

void expect(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

Array noise(const mx::Shape& shape, uint64_t seed) {
    return mx::astype(mx::random::normal(shape, mx::float32, 0.0f, 0.5f, mx::random::key(seed)),
                      mx::bfloat16);
}

void same(const Array& a, const Array& b, const char* message) {
    const auto aa = snapshot::readable(a);
    const auto bb = snapshot::readable(b);
    expect(aa.shape() == bb.shape() && aa.dtype() == bb.dtype() &&
           std::memcmp(aa.data<uint8_t>(), bb.data<uint8_t>(), aa.nbytes()) == 0, message);
}

Array rows(const Array& a, int start, int end) {
    return mx::slice(a, {0, start, 0}, {a.shape(0), end, a.shape(2)});
}

void fill(vf::AttentionCache& cache, int count, uint64_t seed) {
    cache.kv_length = count;
    cache.keys = noise({2, count, 256}, seed);
    cache.values = noise({2, count, 256}, seed + 1);
    cache.index_keys = noise({count / 4, 128}, seed + 2);
}

struct Record {
    std::vector<uint8_t> bytes;
    uint32_t cells;
    bool operator==(const Record&) const = default;
};

struct Store {
    std::vector<Record> blocks;
    std::vector<uint8_t> anchor;
    size_t calls = 0;
    size_t largest_batch = 0;
    bool corrupt = false;

    static bool fault(void* context, const paged::CellRequest* requests, size_t count,
                      uint8_t* const* outputs) {
        auto& store = *static_cast<Store*>(context);
        ++store.calls;
        store.largest_batch = std::max(store.largest_batch, count);
        if (store.corrupt) {
            if (count) std::memset(outputs[0], 0xff, paged::cell_bytes);
            return false;
        }
        for (size_t i = 0; i < count; ++i) {
            const auto [block, cell] = requests[i];
            if (block >= store.blocks.size() || cell >= store.blocks[block].cells) return false;
            const auto& record = store.blocks[block];
            const size_t hot = record.bytes.size() - record.cells * paged::cell_bytes;
            std::memcpy(outputs[i], record.bytes.data() + hot + cell * paged::cell_bytes, paged::cell_bytes);
        }
        return true;
    }

    void capture(vf::Session& session) {
        std::vector<uint64_t> ends;
        for (int end = 256; end <= length; end += 256) ends.push_back(end);
        snapshot::export_session(session, length, ends, true,
            [&](bool is_anchor, uint64_t end, std::span<const uint8_t> data, uint32_t cells) {
                if (is_anchor) {
                    expect(cells == 0 && end == length, "anchor layout");
                    anchor.assign(data.begin(), data.end());
                } else {
                    expect(cells == cells_per_block && end == (blocks.size() + 1) * 256, "cell count or order");
                    const size_t hot = data.size() - cells * paged::cell_bytes;
                    expect(hot && hot % snapshot::hot_alignment == 0, "hot block alignment");
                    blocks.push_back({{data.begin(), data.end()}, cells});
                }
                return true;
            });
    }

    void restore(vf::Session& session, int pages, bool hot_only, int threshold = 512) {
        std::vector<std::span<const uint8_t>> records;
        for (const auto& record : blocks) {
            records.emplace_back(record.bytes.data(),
                                 record.bytes.size() - (hot_only ? record.cells * paged::cell_bytes : 0));
        }
        session.flash_mtp.emplace(session.context_len);
        const snapshot::Paging paging{pages ? fault : nullptr, std::shared_ptr<void>(std::shared_ptr<void>{}, this), pages, threshold};
        snapshot::import_session(session, length, records, anchor, session.context_len, paging);
    }
};

void check_snapshot(const vf::Model& model, vf::Session& source, Store& store) {
    store.capture(source);
    expect(store.blocks.size() == length / 256, "snapshot block count");
    const auto& first = store.blocks.front();
    const size_t hot = first.bytes.size() - first.cells * paged::cell_bytes;
    for (int layer = 0; layer < layers; ++layer) {
        const auto& cache = source.layers[layer].attention;
        const auto keys = snapshot::readable(*cache.keys);
        const auto values = snapshot::readable(*cache.values);
        for (int sub = 0; sub < paged::pages_per_block; ++sub) {
            const size_t offset = hot + (layer * paged::pages_per_block + sub) * paged::cell_bytes;
            for (int h = 0; h < 2; ++h) {
                const int token = sub * paged::page_rows;
                const auto* k = keys.data<uint8_t>() + (h * length + token) * paged::row_bytes;
                const auto* v = values.data<uint8_t>() + (h * length + token) * paged::row_bytes;
                const size_t head_bytes = paged::page_rows * paged::row_bytes;
                expect(std::memcmp(first.bytes.data() + offset + h * head_bytes, k, head_bytes) == 0 &&
                       std::memcmp(first.bytes.data() + offset + paged::plane_bytes + h * head_bytes,
                                   v, head_bytes) == 0, "cell plane or head order");
            }
        }
    }

    for (const int pages : {0, 3}) {
        vf::Session resident(model, 4096);
        store.restore(resident, pages, false, 4096);
        expect(!resident.layers[0].attention.paged, "small snapshot should stay resident");
        for (int layer = 0; layer < layers; ++layer) {
            const auto& cache = resident.layers[layer].attention;
            expect(cache.keys && cache.values && cache.keys->is_available() && cache.values->is_available(),
                   "resident restore must preallocate target capacity without lazy slice_update");
        }
        Store replay;
        replay.capture(resident);
        expect(replay.blocks == store.blocks && replay.anchor == store.anchor, "resident snapshot round trip");
    }

    vf::Session cold(model, 4096);
    store.restore(cold, 3, true);
    expect(store.calls == 0, "paged import read cold cells");
    for (int layer = 0; layer < layers; ++layer) {
        auto& cache = cold.layers[layer].attention;
        expect(cache.paged && cache.kv_length == length && !cache.keys && !cache.values &&
               cache.paged->keys.shape(1) == 3 * paged::page_rows, "paged cache layout");
        same(*cache.index_keys, *source.layers[layer].attention.index_keys, "hot index bank");
    }
    expect(!cold.flash_mtp->attention.paged && cold.flash_mtp->offset() == length - 1, "MTP head stays hot");
    same(*cold.flash_mtp->attention.keys, *source.flash_mtp->attention.keys, "MTP head keys");
    Store replay;
    replay.capture(cold);
    expect(replay.blocks == store.blocks && replay.anchor == store.anchor, "paged snapshot round trip");
    expect(store.largest_batch == 3, "paged export did not batch to its slot capacity");
}

void check_snapshot_abi(const vf::Model& model, vf::Session& source, Store& store) {
    struct Provider {
        Store& store;
        int& drops;
        ~Provider() { ++drops; }
    };
    const auto fault = [](void* context, const paged::CellRequest* requests, size_t count,
                          uint8_t* const* outputs) {
        return Store::fault(&static_cast<Provider*>(context)->store, requests, count, outputs);
    };
    const auto release = [](void* context) { delete static_cast<Provider*>(context); };
    const auto sink = [](void* context, uint32_t kind, uint64_t end, const uint8_t* data,
                         size_t size, uint32_t cells) {
        const auto& expected = *static_cast<const Store*>(context);
        if (kind == 1) {
            return end == length && cells == 0 && size == expected.anchor.size() &&
                std::memcmp(data, expected.anchor.data(), size) == 0;
        }
        const auto& block = expected.blocks.at(end / 256 - 1);
        return cells == block.cells && size == block.bytes.size() &&
            std::memcmp(data, block.bytes.data(), size) == 0;
    };
    std::vector<uint64_t> ends;
    std::vector<const uint8_t*> blocks;
    std::vector<size_t> sizes;
    for (const auto& block : store.blocks) {
        blocks.push_back(block.bytes.data());
        sizes.push_back(block.bytes.size() - block.cells * paged::cell_bytes);
        ends.push_back(ends.size() * 256 + 256);
    }
    char error[1024]{};
    expect(vf_text_session_snapshot_export(&source, length, ends.data(), ends.size(), true,
                                           sink, &store, error, sizeof(error)) == 0, error);

    int drops = 0;
    auto import = [&](vf::Session& session, const std::vector<uint8_t>& anchor) {
        void* importer = nullptr;
        int rc = vf_text_session_snapshot_begin(&session, length, anchor.data(), anchor.size(), 3, fault,
                                                new Provider{store, drops}, release, &importer, error, sizeof(error));
        if (rc != 0) return rc;
        for (size_t i = 0; i < blocks.size(); ++i) {
            rc = vf_text_session_snapshot_block(importer, i, blocks[i], sizes[i], error, sizeof(error));
            if (rc != 0) {
                vf_text_session_snapshot_abort(importer);
                return rc;
            }
        }
        return vf_text_session_snapshot_finish(importer, nullptr, error, sizeof(error));
    };
    {
        vf::Session restored(model, 4096);
        restored.flash_mtp.emplace(restored.context_len);
        const auto calls = store.calls;
        expect(import(restored, store.anchor) == 0, error);
        expect(store.calls == calls && drops == 0, "import faulted a cell or freed the provider");
        expect(vf_text_session_snapshot_export(&restored, length, ends.data(), ends.size(), true,
                                               sink, &store, error, sizeof(error)) == 0, error);
        expect(store.calls > calls && drops == 0, "export failed to use the live provider");

        auto invalid = store.anchor;
        invalid.push_back(0);
        expect(import(restored, invalid) != 0, "import accepted an invalid anchor");
        expect(drops == 2 && !restored.layers[0].attention.paged,
               "failed replacement did not release both providers");
        expect(import(restored, store.anchor) == 0, error);
        restored.reset();
        expect(drops == 3, "reset did not release the provider");

        // Mid-stream abort after staging block 0 must free staged buffers and release the provider.
        // A concurrent second begin on the same session must be rejected without clobbering state.
        void* partial = nullptr;
        expect(vf_text_session_snapshot_begin(&restored, length, store.anchor.data(), store.anchor.size(), 3, fault,
                                              new Provider{store, drops}, release, &partial, error, sizeof(error)) == 0,
               error);
        void* dup = nullptr;
        expect(vf_text_session_snapshot_begin(&restored, length, store.anchor.data(), store.anchor.size(), 3, fault,
                                              new Provider{store, drops}, release, &dup, error, sizeof(error)) != 0,
               "concurrent begin on same session must fail");
        expect(dup == nullptr && drops == 4, "rejected duplicate begin must release its provider");
        expect(vf_text_session_snapshot_block(partial, 0, blocks[0], sizes[0], error, sizeof(error)) == 0, error);
        vf_text_session_snapshot_abort(partial);
        expect(drops == 5 && !restored.layers[0].attention.paged,
               "mid-stream abort did not release provider or reset session");

        expect(import(restored, store.anchor) == 0, error);
    }
    expect(drops == 6, "session destruction did not release the provider");
}

void check_clock_and_rollback(const vf::Model& model, Store& store, const Array& source) {
    vf::Session cold(model, 4096);
    store.restore(cold, 3, true);
    auto& cache = cold.layers[0].attention;
    auto& pool = *cache.paged;
    const auto turn = cold.savepoint(false);
    auto k = noise({2, 1, 256}, 81);
    auto v = noise({2, 1, 256}, 82);
    cache.paged->append(k, v, length);
    cache.kv_length = length + 1;
    const int dirty = pool.physical_page(length / 32);
    const auto step = cold.savepoint(true);
    auto appended_k = noise({2, 32, 256}, 83);
    auto appended_v = noise({2, 32, 256}, 84);
    pool.append(appended_k, appended_v, length + 1);
    cache.kv_length = length + 33;
    pool.fault_pages({4});
    const int kept = pool.physical_page(4);
    cold.rollback(step);
    expect(cache.kv_length == length + 1 && pool.physical_page(4) == kept &&
           pool.physical_page(length / 32 + 1) == -1 && pool.physical_page(length / 32) == dirty,
           "step rollback changed history or kept a rejected page");
    auto before = mx::take(pool.keys, pool.remap(Array({128}), cache.kv_length), 1);
    mx::async_eval(before);
    pool.fault_pages({5, 6});
    same(before, rows(source, 128, 129), "a reused slot changed a submitted read");
    expect(pool.physical_page(4) == -1 && pool.physical_page(length / 32) == dirty, "clock eviction");
    auto reloaded = mx::take(pool.keys, pool.remap(Array({128}), cache.kv_length), 1);
    same(reloaded, rows(source, 128, 129), "evicted page reloaded with different bits");
    expect(store.largest_batch >= 2, "fault callback did not batch");
    const int history = pool.physical_page(4);
    store.corrupt = true;
    bool failed = false;
    try {
        pool.fault_pages({10});
    } catch (const std::runtime_error&) {
        failed = true;
    }
    store.corrupt = false;
    expect(failed && pool.physical_page(10) == -1 && pool.physical_page(4) == history &&
           pool.physical_page(length / 32) == dirty, "failed fault published a cell or lost a page");
    cold.rollback(turn);
    expect(cache.kv_length == length && pool.physical_page(length / 32) == -1 &&
           pool.physical_page(4) == history, "turn rollback discarded cold history");
}

void check_pair_remap(Store& store, const vf::AttentionCache& source) {
    paged::Pool pool(3, length, 0, Store::fault, std::shared_ptr<void>(std::shared_ptr<void>{}, &store));
    const auto k = noise({2, 2, 256}, 87);
    const auto v = noise({2, 2, 256}, 88);
    paged::Pool::Append append{&pool, k, v, length};

    vf::flash_batch_qsa::Tokens picks;
    std::vector<Array> packed;
    for (int r = 0; r < 2; ++r) {
        const int cold = (4 + r) * paged::page_rows;
        auto tokens = mx::concatenate({mx::arange(cold, cold + 4), mx::arange(length, length + r + 1)}, 0);
        picks.push_back(mx::reshape(tokens, {1, 5 + r}));
        packed.push_back(mx::concatenate(
            {picks.back(), mx::full({1, vf::flash_batch_qsa::token_slots - 5 - r}, -1, mx::int32)}, 1));
    }
    picks.packed = mx::concatenate(packed, 0);
    const auto calls = store.calls;
    expect(k.status() == Array::Status::unscheduled && picks.front().status() == Array::Status::unscheduled,
           "pair fixtures must start unevaluated");
    expect(vf::flash_batch_qsa::remap_lanes(picks, std::span(&append, 1), 2),
           "pair remap did not use the page pool");
    expect(append.written && store.calls == calls + 1 && pool.slot_capacity() == 3,
           "pair remap did not publish the append and fault both cold pages in one batch");
    expect(picks.packed.has_value(), "pair remap lost packed indices");

    std::vector<Array> reads;
    for (int r = 0; r < 2; ++r) {
        same(mx::slice(*picks.packed, {r, 0}, {r + 1, 5 + r}), picks[r], "packed pair indices differ");
        const auto indices = mx::reshape(picks[r], {5 + r});
        reads.push_back(mx::take(pool.keys, indices, 1));
        reads.push_back(mx::take(pool.values, indices, 1));
    }
    mx::async_eval(reads);
    pool.fault_pages({6, 7});
    expect(pool.physical_page(4) == -1 && pool.physical_page(5) == -1,
           "pair read test did not reuse both submitted cold slots");
    for (int r = 0; r < 2; ++r) {
        const int cold = (4 + r) * paged::page_rows;
        same(reads[2 * r], mx::concatenate({rows(*source.keys, cold, cold + 4), rows(k, 0, r + 1)}, 1),
             "pair key remap 0 ULP across slot reuse");
        same(reads[2 * r + 1], mx::concatenate({rows(*source.values, cold, cold + 4), rows(v, 0, r + 1)}, 1),
             "pair value remap 0 ULP across slot reuse");
    }
}

void check_growth(Store& store, const vf::AttentionCache& source) {
    paged::Pool pool(2, length, 0, Store::fault, std::shared_ptr<void>(std::shared_ptr<void>{}, &store));
    const auto k = noise({2, 160, 256}, 85);
    const auto v = noise({2, 160, 256}, 86);
    pool.append(rows(k, 0, 64), rows(v, 0, 64), length);
    const int initial_capacity = pool.slot_capacity();
    const auto initial_k = pool.keys.id();
    const auto initial_v = pool.values.id();
    const int first_dirty = pool.physical_page(length / 32);
    expect(initial_capacity == 2, "initial append grew a pool with free slots");

    store.corrupt = true;
    bool failed = false;
    try {
        pool.fault_pages({4, 5});
    } catch (const std::runtime_error&) {
        failed = true;
    }
    store.corrupt = false;
    expect(failed && pool.slot_capacity() == initial_capacity && pool.keys.id() == initial_k &&
           pool.values.id() == initial_v && pool.physical_page(length / 32) == first_dirty &&
           pool.physical_page(4) == -1 && pool.physical_page(5) == -1, "failed read grew or mutated the pool");

    const auto selected_dirty = pool.remap(mx::arange(length, length + 64), length + 64);
    const auto in_flight = mx::take(pool.keys, selected_dirty, 1);
    mx::async_eval(in_flight);
    pool.fault_pages({4, 5});
    const int expanded = pool.slot_capacity();
    expect(expanded >= 4 && pool.physical_page(length / 32) == first_dirty, "active selection growth");
    same(in_flight, rows(k, 0, 64), "growth invalidated an older GPU read");
    auto selected = pool.remap(mx::arange(128, 192), length + 64);
    same(mx::take(pool.keys, selected, 1), rows(*source.keys, 128, 192), "faulted keys after growth");
    same(mx::take(pool.values, selected, 1), rows(*source.values, 128, 192), "faulted values after growth");

    pool.append(rows(k, 64, 128), rows(v, 64, 128), length + 64);
    expect(pool.slot_capacity() == expanded, "append grew a pool with evictable pages");
    pool.append(rows(k, 128, 160), rows(v, 128, 160), length + 128);
    expect(pool.slot_capacity() > expanded, "dirty pages did not trigger growth");
    selected = pool.remap(mx::arange(length, length + 160), length + 160);
    same(mx::take(pool.keys, selected, 1), k, "dirty keys after growth");
    same(mx::take(pool.values, selected, 1), v, "dirty values after growth");
}

void poison(paged::Pool& pool) {
    const auto fill_nan = [](Array& a) {
        std::fill_n(a.data<uint16_t>(), a.size(), uint16_t{0x7fc0});
    };
    fill_nan(pool.keys);
    fill_nan(pool.values);
}

void check_decode(const vf::Model& model, Store& store, const vf::Session& source) {
    for (const int width : {1, 2, 4}) {
        std::vector<std::unique_ptr<vf::Session>> sessions;
        std::vector<Array> q, k, v, physical_k, physical_v;
        vf::flash_batch_qsa::Tokens logical, physical;
        for (int n = 0; n < width; ++n) {
            auto session = std::make_unique<vf::Session>(model, 4096);
            store.restore(*session, 3, true);
            auto& cache = session->layers[n % layers].attention;
            auto& pool = *cache.paged;
            poison(pool);
            const int tail = n % 3 + 1;
            auto key = noise({2, tail, 256}, 400 + n);
            auto value = noise({2, tail, 256}, 410 + n);
            const auto& resident = source.layers[n % layers].attention;
            k.push_back(mx::concatenate({*resident.keys, key}, 1));
            v.push_back(mx::concatenate({*resident.values, value}, 1));
            q.push_back(noise({1, 16, 256}, 420 + n));
            const int first = n * 32;
            auto selected = mx::reshape(mx::concatenate({mx::arange(first, first + 2048),
                                                        mx::arange(length, length + tail)}),
                                        {1, 2048 + tail});
            logical.push_back(selected);
            paged::Pool::Append append{&pool, key, value, length};
            physical.push_back(pool.remap(selected, length + tail, std::span(&append, 1)));
            physical_k.push_back(pool.keys);
            physical_v.push_back(pool.values);
            sessions.push_back(std::move(session));
        }
        if (width == 1) {
            const auto before = vf::qsa_indexed_decode::attention(q[0], k[0], v[0], logical[0]);
            const auto after = vf::qsa_indexed_decode::attention(q[0], physical_k[0], physical_v[0], physical[0]);
            expect(before && after, "singleton indexed kernel did not run");
            same(*before, *after, "singleton indexed 0 ULP");
        } else {
            const auto before = vf::flash_batch_qsa::attention(q, k, v, logical);
            const auto after = vf::flash_batch_qsa::attention(q, physical_k, physical_v, physical);
            expect(before && after, "batched indexed kernel did not run");
            for (int n = 0; n < width; ++n) same((*before)[n], (*after)[n], "batched indexed 0 ULP");
        }
    }
}

void check_prefill(const vf::Model& model, Store& store, const vf::AttentionCache& source,
                   vf::qsa_native::Route route) {
    vf::Session cold(model, 4096);
    store.restore(cold, 76, true);
    auto& cache = cold.layers[0].attention;
    poison(*cache.paged);
    auto k = noise({2, 35, 256}, 70);
    auto v = noise({2, 35, 256}, 71);
    const auto resident_k = mx::concatenate({*source.keys, k}, 1);
    const auto resident_v = mx::concatenate({*source.values, v}, 1);
    paged::Pool::Append pending{cache.paged.get(), k, v, length};
    const auto q = noise({35, 16, 256}, 72);
    const auto iq = noise({35, 4, 128}, 73);
    const auto ik = mx::concatenate({*source.index_keys, noise({35 / 4, 128}, 74)}, 0);
    const auto run = [&](const Array& keys, const Array& values, paged::Pool* pool) {
        const auto appends = pool ? std::span(&pending, 1) : std::span<paged::Pool::Append>{};
        if (route == vf::qsa_native::Route::portable) {
            return vf::attention_detail::sparse_rows(q, keys, values, iq, ik, length, false, 0, pool, appends);
        }
        return vf::qsa_native::rows(q, keys, values, iq, ik, length, route, pool, appends);
    };
    const auto dispatches = vf::qsa_native::counts.paged_dispatches;
    same(run(resident_k, resident_v, nullptr), run(k, v, cache.paged.get()), "append prefill 0 ULP");
    if (route != vf::qsa_native::Route::portable) {
        expect(vf::qsa_native::counts.paged_dispatches - dispatches == 1,
               "35 prefill rows should use one paged dispatch");
        expect(cache.paged->slot_capacity() == 76, "prefill grew a pool that fits the batch");
    }
}

void check_prefill_batch_split(Store& store, const vf::AttentionCache& source, vf::qsa_native::Route route) {
    paged::Pool pool(65, length, 0, Store::fault, std::shared_ptr<void>(std::shared_ptr<void>{}, &store));
    poison(pool);
    const auto k = noise({2, 2, 256}, 75);
    const auto v = noise({2, 2, 256}, 76);
    pool.append(k, v, length);
    const auto q = noise({1, 16, 2, 256}, 77);
    const auto picks = mx::reshape(mx::concatenate({mx::arange(512), mx::arange(8, 520)}, 0), {2, 512});
    const auto run = [&](const Array& keys, const Array& values, paged::Pool* state) {
        return vf::qsa_native::indexed_attention(q, mx::expand_dims(keys, 0), mx::expand_dims(values, 0),
                                                  picks, length, route, state);
    };
    const auto native_k = mx::concatenate({*source.keys, k}, 1);
    const auto native_v = mx::concatenate({*source.values, v}, 1);
    const auto dispatches = vf::qsa_native::counts.paged_dispatches;
    same(run(native_k, native_v, nullptr), run(pool.keys, pool.values, &pool), "split prefill 0 ULP");
    expect(vf::qsa_native::counts.paged_dispatches - dispatches == 2 && pool.slot_capacity() == 65,
           "overlapping query selections should split without growing the pool");
}

void check_long_append_pool_growth(Store& store, const vf::AttentionCache& source) {
    constexpr int append_tokens = 32768;
    constexpr int chunk_tokens = 4096;
    constexpr int dirty_pages = append_tokens / paged::page_rows;
    const auto appended_k = noise({2, append_tokens, 256}, 910);
    const auto appended_v = noise({2, append_tokens, 256}, 911);
    mx::eval(appended_k, appended_v);

    // Pre-sized pool covering cold pages plus all 32K dirty pages must never grow.
    constexpr int pre_sized_slots = 76 + dirty_pages;
    paged::Pool budgeted(pre_sized_slots, length, 0, Store::fault,
                         std::shared_ptr<void>(std::shared_ptr<void>{}, &store));
    poison(budgeted);
    for (int offset = 0; offset < append_tokens; offset += chunk_tokens) {
        budgeted.append(rows(appended_k, offset, offset + chunk_tokens),
                        rows(appended_v, offset, offset + chunk_tokens),
                        length + offset);
    }
    expect(budgeted.slot_capacity() == pre_sized_slots,
           "pre-sized 32K append pool must not reallocate");
    const auto budgeted_probe = mx::concatenate(
        {mx::arange(128, 160), mx::arange(length, length + 32),
         mx::arange(length + append_tokens - 64, length + append_tokens)},
        0);
    const auto budgeted_mapped = budgeted.remap(budgeted_probe, length + append_tokens);
    const auto ref_k = mx::concatenate({rows(*source.keys, 128, 160),
                                        rows(appended_k, 0, 32),
                                        rows(appended_k, append_tokens - 64, append_tokens)},
                                       1);
    const auto ref_v = mx::concatenate({rows(*source.values, 128, 160),
                                        rows(appended_v, 0, 32),
                                        rows(appended_v, append_tokens - 64, append_tokens)},
                                       1);
    same(mx::take(budgeted.keys, budgeted_mapped, 1), ref_k, "pre-sized 32K append keys 0 ULP");
    same(mx::take(budgeted.values, budgeted_mapped, 1), ref_v, "pre-sized 32K append values 0 ULP");
    expect(budgeted.slot_capacity() == pre_sized_slots,
           "cold page fault after pre-sized 32K append must not grow the pool");

    // Small initial slot pool must grow across 32K append and keep 0 ULP parity.
    paged::Pool small(4, length, 0, Store::fault,
                      std::shared_ptr<void>(std::shared_ptr<void>{}, &store));
    poison(small);
    for (int offset = 0; offset < append_tokens; offset += chunk_tokens) {
        small.append(rows(appended_k, offset, offset + chunk_tokens),
                     rows(appended_v, offset, offset + chunk_tokens),
                     length + offset);
    }
    expect(small.slot_capacity() >= dirty_pages,
           "small initial pool did not grow to cover 32K dirty pages");
    const auto small_mapped = small.remap(budgeted_probe, length + append_tokens);
    same(mx::take(small.keys, small_mapped, 1), ref_k, "grown 32K append keys 0 ULP");
    same(mx::take(small.values, small_mapped, 1), ref_v, "grown 32K append values 0 ULP");
}

void check_long_append_prefill(const vf::Model& model, Store& store, const vf::AttentionCache& source,
                               vf::qsa_native::Route route) {
    constexpr int append_tokens = 32768;
    constexpr int chunk_tokens = 4096;
    constexpr int query_rows = 64;
    constexpr int dirty_pages = append_tokens / paged::page_rows;
    constexpr int budgeted_slots = 76 + dirty_pages;

    const auto appended_k = noise({2, append_tokens, 256}, 920);
    const auto appended_v = noise({2, append_tokens, 256}, 921);
    const auto resident_k = mx::concatenate({*source.keys, appended_k}, 1);
    const auto resident_v = mx::concatenate({*source.values, appended_v}, 1);
    const auto q = noise({1, 16, query_rows, 256}, 922);

    // Select a mix of cold prefix blocks and far-tail dirty blocks for all 64 query rows.
    std::vector<int32_t> pick_data(size_t(query_rows) * 512);
    const int total_blocks = (length + append_tokens) / 4;
    for (int r = 0; r < query_rows; ++r) {
        auto* row = pick_data.data() + size_t(r) * 512;
        for (int i = 0; i < 256; ++i) {
            row[i] = i;
        }
        for (int i = 0; i < 256; ++i) {
            row[256 + i] = total_blocks - 512 + i;
        }
    }
    const Array picks(pick_data.data(), {query_rows, 512}, mx::int32);
    const int past = length + append_tokens - query_rows;
    const auto resident_out = vf::qsa_native::indexed_attention(
        q, mx::expand_dims(resident_k, 0), mx::expand_dims(resident_v, 0), picks, past, route, nullptr);

    // Budgeted restore: zero reallocations and single full-batch 64-row dispatch without count=1 halving.
    {
        vf::Session cold(model, length + append_tokens + 256);
        store.restore(cold, budgeted_slots, true);
        auto& pool = *cold.layers[0].attention.paged;
        poison(pool);
        for (int offset = 0; offset < append_tokens; offset += chunk_tokens) {
            pool.append(rows(appended_k, offset, offset + chunk_tokens),
                        rows(appended_v, offset, offset + chunk_tokens),
                        length + offset);
        }
        const auto dispatches = vf::qsa_native::counts.paged_dispatches;
        const auto paged_out = vf::qsa_native::indexed_attention(
            q, mx::expand_dims(pool.keys, 0), mx::expand_dims(pool.values, 0), picks, past, route, &pool);
        same(resident_out, paged_out, "budgeted 32K append indexed attention 0 ULP");
        expect(pool.slot_capacity() == budgeted_slots,
               "budgeted 32K append triggered unexpected pool growth");
        expect(vf::qsa_native::counts.paged_dispatches - dispatches == 1,
               "budgeted 32K append degraded below a single 64-row batch dispatch");
    }

    // Small initial slot pool: triggers growth during 32K append and still matches resident 0 ULP.
    {
        vf::Session cold(model, length + append_tokens + 256);
        store.restore(cold, 4, true);
        auto& pool = *cold.layers[0].attention.paged;
        poison(pool);
        for (int offset = 0; offset < append_tokens; offset += chunk_tokens) {
            pool.append(rows(appended_k, offset, offset + chunk_tokens),
                        rows(appended_v, offset, offset + chunk_tokens),
                        length + offset);
        }
        expect(pool.slot_capacity() >= dirty_pages,
               "small initial slot pool did not grow during 32K append");
        const auto paged_out = vf::qsa_native::indexed_attention(
            q, mx::expand_dims(pool.keys, 0), mx::expand_dims(pool.values, 0), picks, past, route, &pool);
        same(resident_out, paged_out, "grown 32K append indexed attention 0 ULP");
    }
}

void check_mtp(const vf::Model& model, Store& store) {
    vf::Weights weights;
    const std::string prefix = "attention";
    weights.tensors.emplace(prefix + ".q_norm.weight", mx::ones({256}, mx::bfloat16));
    weights.tensors.emplace(prefix + ".k_norm.weight", mx::ones({256}, mx::bfloat16));
    weights.tensors.emplace(prefix + ".indexer.q_layernorm.weight", mx::ones({128}, mx::bfloat16));
    weights.tensors.emplace(prefix + ".indexer.k_layernorm.weight", mx::ones({128}, mx::bfloat16));
    const vf::attention_detail::FullInputs projected{
        noise({8, 16 * 512}, 91), noise({8, 2 * 256}, 92),
        noise({8, 2 * 256}, 93), noise({8, 5 * 128}, 94),
    };

    const auto verify_one_lane = [&](int pages, int rows) {
        vf::Session session(model, 4096);
        store.restore(session, pages, pages != 0);
        auto& cache = session.layers[0].attention;
        int marks = 0;
        auto output = vf::flash_mtp::full_attention_rows(weights, prefix, projected.segment(0, rows),
            vf::flash_mtp::position_rows(length, rows), cache, model.rotary, true,
            [&](int row, const vf::AttentionCache& partial) {
                expect(partial.kv_length == length + row + 1, "MTP intermediate frontier");
                ++marks;
            });
        expect(cache.kv_length == length + rows && marks == rows - 1, "MTP final frontier");
        mx::eval(output);
        return output;
    };
    same(verify_one_lane(0, 2), verify_one_lane(3, 2), "two-row MTP verification 0 ULP");
    same(verify_one_lane(0, 8), verify_one_lane(3, 8), "eight-row MTP verification 0 ULP");

    const auto pairs = [&](int pages) {
        vf::Session first(model, 4096), second(model, 4096);
        store.restore(first, pages, pages != 0);
        store.restore(second, pages, pages != 0);
        std::array<vf::AttentionCache*, 2> caches{&first.layers[0].attention, &second.layers[1].attention};
        const auto positions = vf::flash_mtp::position_rows(length, 2);
        int marks = 0;
        const auto dispatches = vf::flash_batch_qsa::attention_calls[2];
        auto output = vf::flash_mtp::full_attention_pair_lanes(weights, prefix, projected.segment(0, 4),
            mx::concatenate({positions, positions}, 0), caches, model.rotary, true,
            [&](int, const vf::AttentionCache& partial) {
                expect(partial.kv_length == length + 1, "MTP pair intermediate frontier");
                ++marks;
            });
        expect(output && marks == 2 && caches[0]->kv_length == length + 2 &&
               caches[1]->kv_length == length + 2, "batched MTP pair did not finish both lanes");
        expect(vf::flash_batch_qsa::attention_calls[2] == dispatches + 1, "batched MTP pair kernel did not run");
        mx::eval(*output);
        return *output;
    };
    same(pairs(0), pairs(3), "batched MTP pair verification 0 ULP");
}

void check_index_key_qmm_quant_guards(bool cpu) {
    const bool expect_nax = !cpu && std::string_view(mx::version()) == "0.32.5" &&
        mx::default_device() == mx::Device::gpu && mx::metal::is_nax_available();
    const auto make_weights = [](int k, int bits, int group, mx::Dtype dtype, uint64_t seed) {
        vf::Weights w;
        w.defaults = {group, bits};
        auto wf = mx::astype(mx::random::normal({640, k}, mx::float32, 0.0f, 0.05f, mx::random::key(seed)), dtype);
        auto tup = mx::quantize(wf, group, bits, "affine");
        mx::eval(tup[0], tup[1], tup[2]);
        w.tensors.emplace("p.weight", tup[0]);
        w.tensors.emplace("p.scales", tup[1]);
        w.tensors.emplace("p.biases", tup[2]);
        w.overrides.emplace("p", vf::Quant{group, bits});
        return w;
    };
    const auto stock_key = [](const vf::Weights& w, const Array& x) {
        return mx::slice(w.linear(x, "p", false), {0, 512}, {x.shape(0), 640});
    };

    // 5-bit across g32, g64, g128 and K=2048/2560 in both BF16 and FP16.
    for (mx::Dtype dt : {mx::bfloat16, mx::float16}) {
        for (int group : {32, 64, 128}) {
            for (int k : {2048, 2560}) {
                auto w = make_weights(k, 5, group, dt, 8100 + group * 10 + k + (dt == mx::float16 ? 1 : 0));
                for (int rows : {33, 64}) {
                    auto x = mx::astype(mx::random::normal({rows, k}, mx::float32, 0.0f, 0.5f, mx::random::key(8200 + rows)), dt);
                    mx::eval(x);
                    auto got = vf::flash_mtp::project_index_k(w, "p", x, false);
                    const bool used_qmm = got.has_primitive() &&
                        std::string_view(got.primitive().name()) == "FlashMTPIndexKeyQmm";
                    expect(used_qmm == expect_nax, "IndexKeyQmm 5-bit dispatch mismatch");
                    auto ref = stock_key(w, x);
                    same(got, ref, "IndexKeyQmm 5-bit BF16/FP16 0 ULP");
                }
            }
        }
    }

    // Fallback guards: rows < 33, exact_lanes=true, and unsupported bits=3.
    {
        auto w5 = make_weights(2560, 5, 64, mx::bfloat16, 8301);
        auto x16 = mx::astype(mx::random::normal({16, 2560}, mx::float32, 0.0f, 0.5f, mx::random::key(8302)), mx::bfloat16);
        auto x64 = mx::astype(mx::random::normal({64, 2560}, mx::float32, 0.0f, 0.5f, mx::random::key(8303)), mx::bfloat16);
        mx::eval(x16, x64);
        auto out_short = vf::flash_mtp::project_index_k(w5, "p", x16, false);
        expect(!(out_short.has_primitive() && std::string_view(out_short.primitive().name()) == "FlashMTPIndexKeyQmm"),
               "rows < 33 must stay on stock path");
        same(out_short, stock_key(w5, x16), "rows < 33 fallback 0 ULP");

        auto out_exact = vf::flash_mtp::project_index_k(w5, "p", x64, true);
        expect(!(out_exact.has_primitive() && std::string_view(out_exact.primitive().name()) == "FlashMTPIndexKeyQmm"),
               "exact_lanes=true must stay on stock path");
        same(out_exact, mx::slice(w5.linear(x64, "p", true), {0, 512}, {64, 640}), "exact_lanes fallback 0 ULP");

        auto w3 = make_weights(2560, 3, 64, mx::bfloat16, 8304);
        auto out_b3 = vf::flash_mtp::project_index_k(w3, "p", x64, false);
        expect(!(out_b3.has_primitive() && std::string_view(out_b3.primitive().name()) == "FlashMTPIndexKeyQmm"),
               "bits=3 must stay on stock path");
        same(out_b3, stock_key(w3, x64), "bits=3 fallback 0 ULP");
    }

    // Extreme single-row isolation (0x7f7f, 0x8000, 0x0001) beside finite rows.
    {
        auto w5 = make_weights(2560, 5, 64, mx::bfloat16, 8401);
        std::vector<uint16_t> raw(64 * 2560, 0x3f80u);
        for (int c = 0; c < 2560; ++c) {
            raw[c] = (c == 0) ? 0x7f7fu : (c == 1) ? 0x0001u : 0x8000u;
        }
        Array x_ext = mx::view(Array(raw.data(), {64, 2560}, mx::uint16), mx::bfloat16);
        mx::eval(x_ext);
        mx::synchronize();
        const auto* xp = x_ext.data<uint16_t>();
        expect(xp[0] == 0x7f7fu && xp[1] == 0x0001u && xp[2] == 0x8000u,
               "IndexKeyQmm extreme input preserves 0x7f7f 0x0001 0x8000");
        auto got = vf::flash_mtp::project_index_k(w5, "p", x_ext, false);
        const bool used_qmm = got.has_primitive() &&
            std::string_view(got.primitive().name()) == "FlashMTPIndexKeyQmm";
        expect(used_qmm == expect_nax, "IndexKeyQmm 5-bit extreme row dispatch mismatch");
        auto ref = stock_key(w5, x_ext);
        auto row1 = mx::astype(mx::slice(got, {1, 0}, {2, 128}), mx::float32);
        mx::eval(got, ref, row1);
        expect(mx::all(mx::isfinite(row1)).item<bool>(), "IndexKeyQmm neighbor row must stay finite");
        same(got, ref, "IndexKeyQmm 5-bit extreme row 0 ULP");
    }

    // Physical qNaN allocator pool reuse (GPU path).
    if (!cpu) {
        auto w5 = make_weights(2560, 5, 64, mx::bfloat16, 8501);
        auto x64 = mx::astype(mx::random::normal({64, 2560}, mx::float32, 0.0f, 0.5f, mx::random::key(8502)), mx::bfloat16);
        mx::eval(x64);
        mx::synchronize();
        mx::clear_cache();
        std::unordered_set<uintptr_t> poisoned;
        {
            std::vector<Array> junk;
            for (int i = 0; i < 8; ++i) {
                Array qnan = mx::view(mx::full({64, 128}, uint16_t(0x7fc0), mx::uint16), mx::bfloat16);
                mx::eval(qnan);
                poisoned.insert(reinterpret_cast<uintptr_t>(qnan.data<void>()));
                junk.push_back(std::move(qnan));
            }
            mx::synchronize();
        }
        auto got = vf::flash_mtp::project_index_k(w5, "p", x64, false);
        mx::eval(got);
        mx::synchronize();
        if (expect_nax) {
            expect(poisoned.contains(reinterpret_cast<uintptr_t>(got.data<void>())),
                   "IndexKeyQmm 5-bit did not reuse physical qNaN pool");
        }
        same(got, stock_key(w5, x64), "IndexKeyQmm 5-bit qNaN pool 0 ULP");
    }

    // Column-strided lazy slice (stride {1, 2}) with independent unevaluated reference copy.
    {
        auto w5 = make_weights(2560, 5, 64, mx::bfloat16, 8601);
        auto base = mx::astype(mx::random::normal({64, 5120}, mx::float32, 0.0f, 0.5f, mx::random::key(8602)), mx::bfloat16);
        mx::eval(base);
        Array lazy_fused = mx::slice(base, {0, 0}, {64, 5120}, {1, 2});
        Array lazy_ref = mx::slice(base, {0, 0}, {64, 5120}, {1, 2});
        expect(!lazy_fused.is_available() && !lazy_ref.is_available(),
               "IndexKeyQmm column-strided slice must start unevaluated");
        auto got = vf::flash_mtp::project_index_k(w5, "p", lazy_fused, false);
        const bool used_qmm = got.has_primitive() &&
            std::string_view(got.primitive().name()) == "FlashMTPIndexKeyQmm";
        expect(used_qmm == expect_nax, "IndexKeyQmm 5-bit strided slice dispatch mismatch");
        auto ref = stock_key(w5, lazy_ref);
        mx::eval(got, ref, lazy_fused);
        expect(lazy_fused.strides()[1] == 2, "IndexKeyQmm column-strided slice lost stride 2");
        same(got, ref, "IndexKeyQmm 5-bit column-strided lazy slice 0 ULP");
    }
}

void check_live_prefill_promote_and_evict_bit_exact(const vf::Model& model) {
    constexpr int total_tokens = 4096;
    constexpr int chunk_tokens = 512;
    constexpr int pool_pages = 64;
    Store store;
    int drops = 0;
    struct Ctx {
        Store* store;
        int* drops;
        ~Ctx() { ++(*drops); }
    };
    const auto fault = [](void* ctx, const paged::CellRequest* reqs, size_t count, uint8_t* const* outs) {
        return Store::fault(static_cast<Ctx*>(ctx)->store, reqs, count, outs);
    };
    const auto release = [](void* ctx) { delete static_cast<Ctx*>(ctx); };

    const Array full_k0 = noise({2, total_tokens, 256}, 7660);
    const Array full_v0 = noise({2, total_tokens, 256}, 7661);
    const Array full_k1 = noise({2, total_tokens, 256}, 7662);
    const Array full_v1 = noise({2, total_tokens, 256}, 7663);
    const Array full_ik0 = noise({total_tokens / 4, 128}, 7664);
    const Array full_ik1 = noise({total_tokens / 4, 128}, 7665);
    mx::eval(full_k0, full_v0, full_k1, full_v1, full_ik0, full_ik1);

    {
        vf::Session session(model, total_tokens + 256);
        char error[512]{};
        expect(vf_text_session_enable_qsa_paging(&session, pool_pages, fault, new Ctx{&store, &drops},
                                                 release, error, sizeof(error)) == 0, error);

        for (int offset = 0; offset < total_tokens; offset += chunk_tokens) {
            const int end = offset + chunk_tokens;
            session.layers[0].attention.paged->append(rows(full_k0, offset, end), rows(full_v0, offset, end), offset);
            session.layers[1].attention.paged->append(rows(full_k1, offset, end), rows(full_v1, offset, end), offset);
            session.layers[0].attention.kv_length = end;
            session.layers[1].attention.kv_length = end;
            session.layers[0].attention.index_keys = mx::slice(full_ik0, {0, 0}, {end / 4, 128});
            session.layers[1].attention.index_keys = mx::slice(full_ik1, {0, 0}, {end / 4, 128});

            std::vector<uint64_t> ends;
            for (int e = offset + 256; e <= end; e += 256) ends.push_back(e);
            snapshot::export_session(session, end, ends, false,
                [&](bool is_anchor, uint64_t block_end, std::span<const uint8_t> data, uint32_t cells) {
                    expect(!is_anchor && cells == cells_per_block &&
                           block_end == (store.blocks.size() + 1) * 256, "live export block order");
                    store.blocks.push_back({{data.begin(), data.end()}, cells});
                    return true;
                });
            expect(vf_text_session_qsa_promote_cold(&session, static_cast<uint64_t>(end),
                                                    error, sizeof(error)) == 0, error);
        }

        VfQsaPagedStats stats{};
        vf_text_session_qsa_paged_stats(&session, &stats);
        expect(stats.paged_layers == static_cast<uint32_t>(layers), "live paging layer count");
        expect(stats.slot_capacity == static_cast<uint64_t>(pool_pages * layers), "live paging slot capacity");
        expect(stats.allocated_bytes == static_cast<uint64_t>(pool_pages * layers) * paged::cell_bytes,
               "live paging allocated bytes");
        expect(stats.pool_grows == 0, "live promoted prefill must not grow the pool");
        expect(stats.promoted_pages == static_cast<uint64_t>((total_tokens / paged::page_rows) * layers),
               "live promoted page count");
        expect(stats.evictions > 0, "live prefill with 128 pages in 64 slots must evict");

        // Remap evicted early pages (0..2048) in batches that fit the 64-slot pool and verify 0 ULP.
        for (int start = 0; start < 2048; start += 512) {
            const auto probe = mx::arange(start, start + 512);
            const auto m0 = session.layers[0].attention.paged->remap(probe, total_tokens);
            const auto m1 = session.layers[1].attention.paged->remap(probe, total_tokens);
            same(mx::take(session.layers[0].attention.paged->keys, m0, 1), rows(full_k0, start, start + 512),
                 "live evicted layer 0 keys 0 ULP");
            same(mx::take(session.layers[0].attention.paged->values, m0, 1), rows(full_v0, start, start + 512),
                 "live evicted layer 0 values 0 ULP");
            same(mx::take(session.layers[1].attention.paged->keys, m1, 1), rows(full_k1, start, start + 512),
                 "live evicted layer 1 keys 0 ULP");
            same(mx::take(session.layers[1].attention.paged->values, m1, 1), rows(full_v1, start, start + 512),
                 "live evicted layer 1 values 0 ULP");
        }
        // Second remap of the last faulted range must hit resident slots.
        const auto hit_probe = mx::arange(1536, 2048);
        const auto hit_m0 = session.layers[0].attention.paged->remap(hit_probe, total_tokens);
        same(mx::take(session.layers[0].attention.paged->keys, hit_m0, 1), rows(full_k0, 1536, 2048),
             "live hit remap keys 0 ULP");

        vf_text_session_qsa_paged_stats(&session, &stats);
        expect(stats.pool_grows == 0, "remap after live promotion must not grow pool");
        expect(stats.fault_calls > 0 && stats.fault_cells > 0, "evicted early pages must fault from store");
        expect(stats.hit_pages > 0, "resident pages must record hit_pages");
    }
    expect(drops == 1, "live paging context must drop once on session destruction");
}

void check_post_restore_dirty_promote(const vf::Model& model) {
    constexpr int base_tokens = 1024;
    constexpr int append_tokens = 2048;
    constexpr int total_tokens = base_tokens + append_tokens;
    constexpr int chunk_tokens = 512;
    constexpr int pool_pages = 64;

    vf::Session source(model, total_tokens + 256);
    const Array full_k0 = noise({2, total_tokens, 256}, 7670);
    const Array full_v0 = noise({2, total_tokens, 256}, 7671);
    const Array full_k1 = noise({2, total_tokens, 256}, 7672);
    const Array full_v1 = noise({2, total_tokens, 256}, 7673);
    const Array full_ik0 = noise({total_tokens / 4, 128}, 7674);
    const Array full_ik1 = noise({total_tokens / 4, 128}, 7675);
    mx::eval(full_k0, full_v0, full_k1, full_v1, full_ik0, full_ik1);

    source.layers[0].attention.kv_length = base_tokens;
    source.layers[0].attention.keys = rows(full_k0, 0, base_tokens);
    source.layers[0].attention.values = rows(full_v0, 0, base_tokens);
    source.layers[0].attention.index_keys = mx::slice(full_ik0, {0, 0}, {base_tokens / 4, 128});
    source.layers[1].attention.kv_length = base_tokens;
    source.layers[1].attention.keys = rows(full_k1, 0, base_tokens);
    source.layers[1].attention.values = rows(full_v1, 0, base_tokens);
    source.layers[1].attention.index_keys = mx::slice(full_ik1, {0, 0}, {base_tokens / 4, 128});
    source.layers[2].attention.recurrent = noise({1, 2, 4, 8}, 7676);

    Store store;
    std::vector<uint64_t> init_ends;
    for (int e = 256; e <= base_tokens; e += 256) init_ends.push_back(e);
    snapshot::export_session(source, base_tokens, init_ends, true,
        [&](bool is_anchor, uint64_t end, std::span<const uint8_t> data, uint32_t cells) {
            if (is_anchor) {
                store.anchor.assign(data.begin(), data.end());
            } else {
                expect(cells == cells_per_block && end == (store.blocks.size() + 1) * 256, "base snapshot order");
                store.blocks.push_back({{data.begin(), data.end()}, cells});
            }
            return true;
        });

    vf::Session restored(model, total_tokens + 256);
    std::vector<std::span<const uint8_t>> records;
    for (const auto& block : store.blocks) {
        records.emplace_back(block.bytes.data(), block.bytes.size() - block.cells * paged::cell_bytes);
    }
    const snapshot::Paging paging{
        Store::fault, std::shared_ptr<void>(std::shared_ptr<void>{}, &store), pool_pages, 256
    };
    snapshot::import_session(restored, base_tokens, records, store.anchor, restored.context_len, paging);

    char error[512]{};
    for (int offset = base_tokens; offset < total_tokens; offset += chunk_tokens) {
        const int end = offset + chunk_tokens;
        restored.layers[0].attention.paged->append(rows(full_k0, offset, end), rows(full_v0, offset, end), offset);
        restored.layers[1].attention.paged->append(rows(full_k1, offset, end), rows(full_v1, offset, end), offset);
        restored.layers[0].attention.kv_length = end;
        restored.layers[1].attention.kv_length = end;
        restored.layers[0].attention.index_keys = mx::slice(full_ik0, {0, 0}, {end / 4, 128});
        restored.layers[1].attention.index_keys = mx::slice(full_ik1, {0, 0}, {end / 4, 128});

        std::vector<uint64_t> ends;
        for (int e = offset + 256; e <= end; e += 256) ends.push_back(e);
        snapshot::export_session(restored, end, ends, false,
            [&](bool is_anchor, uint64_t block_end, std::span<const uint8_t> data, uint32_t cells) {
                expect(!is_anchor && cells == cells_per_block &&
                       block_end == (store.blocks.size() + 1) * 256, "post-restore export order");
                store.blocks.push_back({{data.begin(), data.end()}, cells});
                return true;
            });
        expect(vf_text_session_qsa_promote_cold(&restored, static_cast<uint64_t>(end),
                                                error, sizeof(error)) == 0, error);
    }

    VfQsaPagedStats stats{};
    vf_text_session_qsa_paged_stats(&restored, &stats);
    expect(stats.pool_grows == 0, "post-restore promoted append must not grow pool");
    expect(stats.promoted_pages == static_cast<uint64_t>((append_tokens / paged::page_rows) * layers),
           "post-restore promoted page count");

    // Verify both original cold prefix (0..1024) and newly promoted tail (1024..3072) are 0 ULP.
    for (int start : {0, 512, 1024, 2048, 2560}) {
        const auto probe = mx::arange(start, start + 512);
        const auto m0 = restored.layers[0].attention.paged->remap(probe, total_tokens);
        const auto m1 = restored.layers[1].attention.paged->remap(probe, total_tokens);
        same(mx::take(restored.layers[0].attention.paged->keys, m0, 1), rows(full_k0, start, start + 512),
             "post-restore layer 0 keys 0 ULP");
        same(mx::take(restored.layers[0].attention.paged->values, m0, 1), rows(full_v0, start, start + 512),
             "post-restore layer 0 values 0 ULP");
        same(mx::take(restored.layers[1].attention.paged->keys, m1, 1), rows(full_k1, start, start + 512),
             "post-restore layer 1 keys 0 ULP");
        same(mx::take(restored.layers[1].attention.paged->values, m1, 1), rows(full_v1, start, start + 512),
             "post-restore layer 1 values 0 ULP");
    }
}

void check_savepoint_and_truncate_guard(const vf::Model& model) {
    Store store;
    const auto fault = [](void* ctx, const paged::CellRequest* reqs, size_t count, uint8_t* const* outs) {
        return Store::fault(static_cast<Store*>(ctx), reqs, count, outs);
    };
    const auto noop_drop = [](void*) {};

    vf::Session session(model, 2048);
    char error[512]{};
    expect(vf_text_session_enable_qsa_paging(&session, 64, fault, &store, noop_drop,
                                             error, sizeof(error)) == 0, error);

    const Array k = noise({2, 1024, 256}, 7680);
    const Array v = noise({2, 1024, 256}, 7681);
    mx::eval(k, v);

    for (int l = 0; l < layers; ++l) {
        session.layers[l].attention.paged->append(rows(k, 0, 512), rows(v, 0, 512), 0);
        session.layers[l].attention.kv_length = 512;
    }
    expect(vf_text_session_qsa_promote_cold(&session, 512, error, sizeof(error)) == 0, error);

    // Truncating into promoted cold prefix must throw.
    bool trunc_rejected = false;
    try {
        session.layers[0].attention.paged->truncate(512 - 1);
    } catch (const std::invalid_argument&) {
        trunc_rejected = true;
    }
    expect(trunc_rejected, "truncate below cold_pages must throw");

    // Active savepoint at 512 blocks promotion past 512, and rollback restores cleanly.
    const uint64_t sp = session.savepoint(false);
    for (int l = 0; l < layers; ++l) {
        session.layers[l].attention.paged->append(rows(k, 512, 1024), rows(v, 512, 1024), 512);
        session.layers[l].attention.kv_length = 1024;
    }
    expect(vf_text_session_qsa_promote_cold(&session, 1024, error, sizeof(error)) != 0,
           "promote_cold past active savepoint must fail");
    expect(session.layers[0].attention.paged->cold_pages() == 512 / paged::page_rows,
           "rejected promote_cold must not advance cold_pages");

    session.rollback(sp);
    expect(session.layers[0].attention.kv_length == 512 &&
           session.layers[1].attention.kv_length == 512, "rollback after blocked promote_cold");
    session.commit(sp);

    for (int l = 0; l < layers; ++l) {
        session.layers[l].attention.paged->append(rows(k, 512, 1024), rows(v, 512, 1024), 512);
        session.layers[l].attention.kv_length = 1024;
    }
    expect(vf_text_session_qsa_promote_cold(&session, 1024, error, sizeof(error)) == 0,
           "promote_cold must succeed once savepoint is committed");
    expect(session.layers[0].attention.paged->cold_pages() == 1024 / paged::page_rows,
           "cold_pages must advance after commit and promote");
}

} // namespace

int main(int argc, char** argv) {
    try {
        const bool cpu = argc == 2 && std::string_view(argv[1]) == "--cpu";
        mx::set_default_device(cpu ? mx::Device::cpu : mx::Device::gpu);
        vf::Model model(false, false);
        model.layers = {{"0", false, false}, {"1", false, false}, {"2", true, false}};
        vf::Session source(model, 4096);
        fill(source.layers[0].attention, length, 10);
        fill(source.layers[1].attention, length, 20);
        source.layers[2].attention.recurrent = noise({1, 2, 4, 8}, 30);
        source.flash_mtp.emplace(source.context_len);
        fill(source.flash_mtp->attention, length - 1, 40);
        Store store;
        check_snapshot(model, source, store);
        check_snapshot_abi(model, source, store);
        check_clock_and_rollback(model, store, *source.layers[0].attention.keys);
        check_growth(store, source.layers[0].attention);
        check_long_append_pool_growth(store, source.layers[0].attention);
        check_pair_remap(store, source.layers[0].attention);
        check_live_prefill_promote_and_evict_bit_exact(model);
        check_post_restore_dirty_promote(model);
        check_savepoint_and_truncate_guard(model);
        check_index_key_qmm_quant_guards(cpu);
        if (!cpu) {
            check_decode(model, store, source);
            check_mtp(model, store);
            check_prefill(model, store, source.layers[0].attention, vf::qsa_native::Route::portable);
            for (const auto route : {vf::qsa_native::Route::metal, vf::qsa_native::Route::nax}) {
                if (route == vf::qsa_native::Route::nax && !mx::metal::is_nax_available()) continue;
                check_prefill(model, store, source.layers[0].attention, route);
                check_prefill_batch_split(store, source.layers[0].attention, route);
                check_long_append_prefill(model, store, source.layers[0].attention, route);
            }
        }
        std::printf("paged QSA parity passed (%s)\n", cpu ? "CPU" : "Metal");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
