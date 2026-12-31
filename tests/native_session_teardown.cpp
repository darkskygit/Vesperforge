// Cache room checks and the release of sessions (synthetic caches without weights).
//
// c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" -isystem "$MLX_ROOT/include/metal_cpp" \
//   native/deepseek41.cpp tests/native_session_teardown.cpp -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" \
//   -lmlx -lobjc -framework Foundation -framework Metal -o target/native_session_teardown

#include "text.cpp"

#include <cstdio>
#include <cstdlib>

// text.cpp reads image rows through the vision library. This test feeds text only.
const mlx::core::array& vf_vision_embedding_array(const void*) {
    throw std::logic_error("no vision embeddings in this test");
}

namespace {
namespace mx = mlx::core;

int failures = 0;
char error[1024];

void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what);
    }
}

void ok(int status) {
    if (status != 0) {
        throw std::runtime_error(error);
    }
}

// A buffer without a GPU command, so its release does not wait for a completion handler.
mx::array buffer(const mx::Shape& shape, mx::Dtype dtype) {
    size_t bytes = dtype.size();
    for (const auto n : shape) {
        bytes *= n;
    }
    return mx::array(mx::allocator::malloc(bytes), shape, dtype);
}

// A cache as decode leaves it: `length` rows in buffers of `capacity` rows.
void fill(vf::AttentionCache& cache, int length, int capacity, bool mirror) {
    cache.kv_length = length;
    cache.keys = buffer({2, capacity, 256}, mx::bfloat16);
    cache.values = buffer({2, capacity, 256}, mx::bfloat16);
    cache.index_bank_rows = length / 4;
    cache.index_keys = buffer({(capacity + 3) / 4, 128}, mx::bfloat16);
    if (mirror) {
        cache.index_keys_f32 = buffer({(capacity + 3) / 4, 128}, mx::float32);
    }
}
}  // namespace

int main() {
    try {
        // This suite models padded banks with the FP32 mirror enabled.
        if (setenv("VESPERFORGE_FLASH_QSA_INDEX_BANK", "1", 1) != 0 ||
            setenv("VESPERFORGE_FLASH_QSA_F32_BANK", "1", 1) != 0) {
            throw std::runtime_error("cannot configure QSA bank switches");
        }
        const uint8_t plan[] = {1, 0};  // One GDN layer and one QSA layer.
        void* model = nullptr;
        ok(vf_text_model_new(plan, 2, 0, 8, true, 64, 8, 0, false, false, &model, error, sizeof error));
        mx::set_cache_limit(0);
        // Qualification retains device-wide scorer constants outside the session.
        (void)vf_qsa_fused_scorer_qualified();
        mx::synchronize(vf::qsa_block_keys::probe_stream());
        const auto before = mx::get_active_memory();
        struct Case {
            const char* name;
            int length, capacity, context;
            bool mirror, room;
        };
        for (const auto& c : std::initializer_list<Case>{
                 {"a bounded session has room up to its last row", 8190, 8191, 8191, true, true},
                 {"a bounded session fits eight more rows", 8000, 8191, 8191, false, true},
                 {"a raised limit past the buffers grows them", 8190, 8191, 16384, true, false},
                 {"a raised limit leaves room inside the buffers", 8100, 8191, 16384, true, true},
                 {"an unbounded session grows past its buffers", 8190, 8192, 0, false, false},
                 {"a short session still grows its caches", 2048, 8191, 8191, false, false}}) {
            void* handle = nullptr;
            if (c.context) {
                ok(vf_text_session_new_bounded(model, c.context, &handle, error, sizeof error));
            } else {
                ok(vf_text_session_new(model, &handle, error, sizeof error));
            }
            auto& session = *static_cast<vf::Session*>(handle);
            check(!vf_text_session_decode_room(handle, 8), "an empty session must report no room");
            fill(session.layers[1].attention, c.length, c.capacity, c.mirror);
            const bool room = c.room && (c.mirror || !vf::attention_detail::index_f32_enabled() ||
                (vf::attention_detail::index_fused_capable(mx::bfloat16) &&
                 vf::attention_detail::index_fused_select(c.length / 4)));
            check(vf_text_session_decode_room(handle, 8) == room, c.name);
            // The head cache counts while its timeline follows the trunk.
            session.flash_mtp.emplace(c.context);
            check(!vf_text_session_decode_room(handle, 8), "an empty head cache must report no room");
            fill(session.flash_mtp->attention, c.length - 1, c.capacity, c.mirror);
            check(vf_text_session_decode_room(handle, 7) == room, c.name);
            session.flash_mtp->invalidate();
            session.flash_mtp->attention.keys.reset();
            check(vf_text_session_decode_room(handle, 8) == room, "a head off its timeline must not count");
            vf_text_session_free(handle);
            check(mx::get_active_memory() == before, "the release must return all device memory");
        }
        // Crossing decode_max_blocks without an existing FP32 index mirror must return false.
        {
            void* handle = nullptr;
            const int past_limit = vf::qsa_block_keys::decode_max_blocks * vf::attention_detail::block_size;
            ok(vf_text_session_new(model, &handle, error, sizeof error));
            auto& session = *static_cast<vf::Session*>(handle);
            auto& cache = session.layers[1].attention;
            cache.kv_length = past_limit;
            cache.index_bank_rows = vf::qsa_block_keys::decode_max_blocks;
            cache.keys = mx::broadcast_to(mx::zeros({1, 1, 1}, mx::bfloat16), {2, past_limit + 16, 256});
            cache.values = mx::broadcast_to(mx::zeros({1, 1, 1}, mx::bfloat16), {2, past_limit + 16, 256});
            cache.index_keys = mx::broadcast_to(mx::zeros({1, 1}, mx::bfloat16),
                                                {vf::qsa_block_keys::decode_max_blocks + 4, 128});
            check(!vf_text_session_decode_room(handle, 8),
                  "crossing decode_max_blocks without an f32 mirror must report no room");
            cache.index_keys_f32 = mx::astype(*cache.index_keys, mx::float32);
            const bool drops_mirror = vf::attention_detail::index_fused_capable(mx::bfloat16) &&
                                      vf::attention_detail::index_fused_select(cache.index_bank_rows);
            check(vf_text_session_decode_room(handle, 8) == !drops_mirror,
                  "crossing decode_max_blocks must detect a mirror dropped by fused scoring");
            cache.index_keys = std::move(cache.index_keys_f32);
            cache.index_keys_f32.reset();
            check(vf_text_session_decode_room(handle, 8),
                  "crossing decode_max_blocks with an FP32 bank must have room");
            vf_text_session_free(handle);
            check(mx::get_active_memory() == before, "the 2M boundary check must release all memory");
        }
        vf_text_session_free(nullptr);
        vf_text_model_free(model);
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("%s: %d failure(s)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
