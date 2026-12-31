// Offline GPU checks for QSA index mirror allocation, rollback and snapshot restore.
// Build and run with tools/run_native_tests.py --suite native_qsa_index_mirror (-Werror).

#include "session_snapshot.hpp"
#include "session_transaction.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <spawn.h>
#include <string_view>
#include <sys/wait.h>

extern char** environ;

namespace {
namespace mx = mlx::core;
namespace qsa = vf::attention_detail;
namespace snapshot = vf::snapshot;
constexpr int dim = qsa::index_head_dim;
constexpr int capacity = 8192;

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

mx::array fixture(mx::Shape shape, uint64_t seed) {
    return mx::astype(mx::random::normal(shape, mx::float32, 0.0f, 1.0f,
                                         mx::random::key(seed)), mx::bfloat16);
}

vf::AttentionCache bank(int active, int padded = capacity) {
    vf::AttentionCache cache;
    cache.index_keys = mx::contiguous(fixture({padded, dim}, 19));
    cache.index_bank_rows = active;
    return cache;
}

void same_bits(mx::array actual, mx::array expected) {
    check(actual.shape() == expected.shape() && actual.dtype() == expected.dtype(),
          "index comparison has different shapes or dtypes");
    actual = mx::contiguous(actual);
    expected = mx::contiguous(expected);
    mx::eval(actual, expected);
    check(std::memcmp(actual.data<uint8_t>(), expected.data<uint8_t>(), actual.nbytes()) == 0,
          "QSA index values differ in bits");
}

void check_scoring(vf::AttentionCache& cache, int mirror_capacity) {
    const auto keys = qsa::index_score_keys(cache);
    const auto stock = qsa::index_prefix(cache);
    const auto expected_dtype = mirror_capacity ? mx::float32 : mx::bfloat16;
    check(keys.dtype() == expected_dtype, "wrong scoring bank dtype");
    check(cache.index_keys_f32.has_value() == (mirror_capacity != 0), "wrong mirror presence");
    if (mirror_capacity) {
        check(cache.index_keys_f32->shape(0) == mirror_capacity, "wrong mirror capacity");
    }
    check(cache.index_f32_rows == (mirror_capacity ? stock.shape(0) : 0), "wrong mirror row count");
    same_bits(keys, mx::astype(stock, expected_dtype));
    const auto query = fixture({1, 4, dim}, 61);
    same_bits(vf::qsa_singleton::row_head_scores(query, keys),
              vf::qsa_singleton::row_head_scores(query, stock));
}

int mirror_capacity_for(int active, bool fused_capable) {
    if (!fused_capable) return capacity;
    if (active <= 512) return 512;
    return vf::qsa_block_keys::select_qualified(active) ? 0 : capacity;
}

void short_prefix_and_rollback(bool fused_capable) {
    auto cache = bank(128);
    const auto builds = qsa::index_f32_builds;
    const int short_capacity = mirror_capacity_for(128, fused_capable);
    check_scoring(cache, short_capacity);
    check(qsa::index_f32_builds == builds + 1, "short prefix did not build one mirror");
    qsa::append_pooled_index(cache, fixture({172, dim}, 23), true);
    const auto mark = vf::transaction::capture(cache);
    qsa::append_pooled_index(cache, fixture({212, dim}, 29), true);
    check_scoring(cache, short_capacity);
    check(qsa::index_f32_builds == builds + 1, "append at 512 rebuilt the mirror");
    qsa::append_pooled_index(cache, fixture({1, dim}, 31), true);
    const int long_capacity = mirror_capacity_for(513, fused_capable);
    check_scoring(cache, long_capacity);

    const auto builds_before_rollback = qsa::index_f32_builds;
    vf::transaction::restore(cache, mark);
    qsa::append_pooled_index(cache, fixture({10, dim}, 37), true);
    check(cache.index_bank_rows == 310, "rollback did not restore the index length");
    check_scoring(cache, long_capacity ? long_capacity : short_capacity);
    check(qsa::index_f32_builds == builds_before_rollback + (long_capacity == 0),
          "wrong mirror allocation count after rollback");

    auto small = bank(128, 256);
    check_scoring(small, 256);
    std::puts("Short-prefix capacity, 512/513 transition and rollback match stock bits");
}

void snapshot_restore(int active, bool fused_capable) {
    auto source = bank(active);
    snapshot::ExportOp export_op;
    export_op.length = active * qsa::block_size;
    snapshot::attention(export_op, source, {});
    mx::eval(*source.index_keys);

    auto restored = bank(128);
    check_scoring(restored, mirror_capacity_for(128, fused_capable));
    snapshot::LayoutOp layout;
    snapshot::attention(layout, restored, {});
    std::vector<snapshot::Staged> staged(layout.maps.size());
    for (size_t field = 0; field < staged.size(); ++field) {
        if (const auto& collected = export_op.fields[field]) {
            staged[field].target_capacity = collected->storage.shape(collected->axis);
        }
    }
    for (int64_t end = snapshot::block_tokens; end <= export_op.length; end += snapshot::block_tokens) {
        std::vector<uint8_t> record;
        snapshot::block_record_into(export_op.fields, end, {}, record);
        auto block = snapshot::open_block(record, end, 0, false);
        snapshot::stage_block(block.hot, end, export_op.length, layout, staged, false);
    }
    snapshot::ImportOp import_op{snapshot::Reader(export_op.anchor.data()), staged, 0};
    snapshot::attention(import_op, restored, {});
    check(!restored.index_keys_f32 && restored.index_f32_rows == 0, "snapshot kept the old mirror");
    same_bits(qsa::index_prefix(restored), qsa::index_prefix(source));
    check_scoring(restored, mirror_capacity_for(active, fused_capable));
    std::printf("Snapshot at %d blocks matches stock bits\n", active);
}

constexpr std::array switches{
    "VESPERFORGE_QSA_FUSED_KEYS",
    "VESPERFORGE_FLASH_QSA_SINGLETON",
    "VESPERFORGE_FLASH_QSA_F32_BANK",
    "VESPERFORGE_FLASH_QSA_INDEX_BANK",
};

void unpadded_repeated_rollback() {
    vf::AttentionCache cache;
    cache.index_keys = fixture({128, dim}, 43);
    const auto expected = *cache.index_keys;
    const auto mark = vf::transaction::capture(cache);
    qsa::append_pooled_index(cache, fixture({2, dim}, 47), false);
    for (int attempt = 0; attempt < 2; ++attempt) {
        vf::transaction::restore(cache, mark);
        check(cache.index_keys->shape(0) == 130, "rollback replaced the physical bank");
        same_bits(qsa::index_prefix(cache), expected);
        check_scoring(cache, 0);
    }
    std::puts("Unpadded repeated rollback hides inactive rows and leaves the mirror disabled");
}

void f32_bank_reuses_original_prefix() {
    auto cache = bank(600);
    cache.index_keys = mx::random::normal({capacity, dim}, mx::float32, 0.0f, 1.0f,
                                         mx::random::key(53));
    const auto expected = mx::slice(*cache.index_keys, {0, 0}, {598, dim});
    const auto builds = qsa::index_f32_builds;
    same_bits(qsa::index_score_keys(cache, 598), expected);
    check(!cache.index_keys_f32 && cache.index_f32_rows == 0, "FP32 bank built a redundant mirror");

    cache.index_keys_f32 = cache.index_keys;
    cache.index_f32_rows = 600;
    same_bits(qsa::index_score_keys(cache, 598), expected);
    check(!cache.index_keys_f32 && cache.index_f32_rows == 0 && qsa::index_f32_builds == builds,
          "FP32 bank kept a redundant mirror");
    std::puts("FP32 scoring reuses the original prefix bit for bit without a mirror");
}

void run_child(std::string_view disabled) {
    for (const auto* name : switches) {
        check(setenv(name, disabled == name ? "0" : "1", 1) == 0, "could not set QSA switch");
    }
    mx::set_default_device(mx::Device::gpu);
    if (disabled.empty()) {
        const bool fused_capable = vf::qsa_block_keys::qualified();
        std::printf("Fused QSA dot scorer qualified: %s\n", fused_capable ? "yes" : "no");
        f32_bank_reuses_original_prefix();
        short_prefix_and_rollback(fused_capable);
        snapshot_restore(128, fused_capable);
        snapshot_restore(576, fused_capable);
    } else {
        const bool bank_off = disabled == switches[3];
        const int expected_capacity = (disabled == switches[2] || bank_off) ? 0 : capacity;
        auto cache = bank(128);
        check_scoring(cache, expected_capacity);
        qsa::append_pooled_index(cache, fixture({472, dim}, 41), true);
        check_scoring(cache, expected_capacity);
        std::printf("%s=0 matches stock bits at 128 and 600 blocks\n", disabled.data());
        if (bank_off) unpadded_repeated_rollback();
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2) {
        run_child(argv[1]);
        return 0;
    }
    // Each child gets fresh function-local static switch values before touching MLX.
    for (const auto* disabled : {"", switches[0], switches[1], switches[2], switches[3]}) {
        const char* child_args[] = {argv[0], disabled, nullptr};
        pid_t child;
        check(posix_spawnp(&child, argv[0], nullptr, nullptr, const_cast<char* const*>(child_args),
                           environ) == 0, "could not spawn QSA test");
        int status;
        check(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0,
              "QSA child test failed");
    }
}
