// Packed BF16 vocabulary head parity and full-size A/B probe.
// clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native \
//   -isystem "$MLX_ROOT/include" -isystem "$MLX_ROOT/include/metal_cpp" \
//   tests/native_dsv41_packed_head.cpp -L "$MLX_ROOT/lib" \
//   -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o native_dsv41_packed_head

#include "bailing_quant.hpp"
#include "deepseek41_linear.hpp"
#include "flash_mtp.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

namespace head = vf::dsv41::packed_head;
namespace stock = vf::dsv41::bf16_gemv;
namespace mx = mlx::core;
using mx::array;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void same_bits(const array& a, const array& b, const char* message) {
    const auto ac = mx::contiguous(a);
    const auto bc = mx::contiguous(b);
    mx::eval(ac, bc);
    require(ac.shape() == bc.shape() && ac.dtype() == bc.dtype() &&
            std::memcmp(ac.data<uint8_t>(), bc.data<uint8_t>(), ac.nbytes()) == 0, message);
}

array fixture(int rows, int k, bool weights) {
    array a(mx::allocator::malloc(size_t(rows) * k * 2), {rows, k}, mx::bfloat16);
    auto* bits = a.data<uint16_t>();
    uint32_t state = 12345;
    for (size_t i = 0; i < a.size(); ++i) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        const uint16_t exp = uint16_t((weights ? 108 : 119) + (state >> 24) % 9);
        bits[i] = uint16_t((state & 0x807f) | (exp << 7));
    }
    if (weights) {
        for (size_t i = 0; i < a.size(); i += 5500) {
            bits[i] = uint16_t((i / 5500) % 2 == 0 ? 0x8000 : 0x0000);
        }
        bits[k + 5] = 0x0001;
        bits[k + 6] = 0x807f;
        bits[k + 7] = 0x1000;
    }
    return a;
}

void streamed_pack_parity() {
    constexpr int n = head::kPackTileRows + 32;
    constexpr int k = 384;
    constexpr off_t offset = 37;
    const auto weight = fixture(n, k, true);
    const auto full = head::pack(weight);
    require(full.has_value(), "fixture must pack");
    const std::unique_ptr<FILE, decltype(&std::fclose)> file(std::tmpfile(), std::fclose);
    require(bool(file), "create packed head fixture file");
    const int fd = fileno(file.get());
    const auto write = [&](const array& value) {
        require(pwrite(fd, value.data<uint16_t>(), value.nbytes(), offset) ==
                    static_cast<ssize_t>(value.nbytes()), "write unaligned head fixture");
    };
    write(weight);
    int pass1 = 0, pass2 = 0;
    const auto check_tile = [&](int& next, int start, int rows, const uint16_t* data) {
        require(start == next && rows == std::min(n - start, head::kPackTileRows), "tile geometry");
        require(std::memcmp(data, weight.data<uint16_t>() + size_t(start) * k,
                            size_t(rows) * k * sizeof(uint16_t)) == 0, "tile bytes");
        next += rows;
    };
    const auto streamed = head::pack_from_fd(fd, offset, n, k, "head fixture",
        [&](int start, int rows, const uint16_t* data) { check_tile(pass1, start, rows, data); },
        [&](int start, int rows, const uint16_t* data) { check_tile(pass2, start, rows, data); });
    require(streamed && pass1 == n && pass2 == n && streamed->base == full->base, "both passes and base");
    const auto same_pack = [&](const head::PackedHead& candidate) {
        same_bits(candidate.blocks, full->blocks, "streamed blocks");
        same_bits(candidate.rare_at, full->rare_at, "streamed rare row offsets");
        same_bits(candidate.rare_col, full->rare_col, "streamed rare columns");
        same_bits(candidate.rare_bits, full->rare_bits, "streamed rare bits");
        same_bits(candidate.params, full->params, "streamed params");
    };
    same_pack(*streamed);
    const auto unpacked = head::unpack(*streamed);
    same_bits(unpacked, weight, "streamed head exact reconstruction");
    constexpr int lo = head::kPackTileRows - 3, hi = head::kPackTileRows + 9;
    same_bits(head::unpack_rows(*streamed, lo, hi), mx::slice(unpacked, {lo, 0}, {hi, k}),
              "unpack rows spanning two tiles");
    require(head::unpack_rows(*streamed, n, n).size() == 0, "empty row slice");

    const std::string key = "lm_head";
    for (const auto* generic : {"0", "1"}) {
        for (const auto* deepseek : {"0", "1"}) {
            setenv("VESPERFORGE_PACKED_HEAD", generic, 1);
            setenv("VESPERFORGE_DSV41_PACKED_HEAD", deepseek, 1);
            vf::Weights text_weights, deepseek_weights;
            const bool text = text_weights.prepare_text_packed_head_from_fd(key, fd, offset, n, k, "text");
            const bool ds = deepseek_weights.prepare_packed_head_from_fd(key, fd, offset, n, k, "DeepSeek");
            require(text == (*generic == '1' && *deepseek == '1') && ds == (*deepseek == '1'),
                    "fd head environment isolation");
            if (text) {
                require(text_weights.text_packed_head && !text_weights.has(key + ".weight"),
                        "text head must only have packed storage");
                same_pack(*text_weights.packed_projection(key));
                vf::Weights dense;
                dense.tensors.emplace(key + ".weight", weight);
                const auto input = fixture(1, k, false);
                for (const auto* bits : {"3", "4"}) {
                    setenv("VESPERFORGE_MTP_DRAFT_HEAD_BITS", bits, 1);
                    const auto expected = vf::flash_mtp::build_draft_head(dense, key, false, k);
                    const auto actual = vf::flash_mtp::build_draft_head(text_weights, key, false, k);
                    require(expected && actual && actual->bits == *bits - '0',
                            "both sources must build the requested draft head");
                    same_bits(actual->weight, expected->weight, "draft words");
                    same_bits(actual->scales, expected->scales, "draft scales");
                    same_bits(actual->biases, expected->biases, "draft biases");
                    same_bits(vf::flash_mtp::project_draft_head(*actual, input, false, false),
                              vf::flash_mtp::project_draft_head(*expected, input, false, false),
                              "draft logits");
                }
                unsetenv("VESPERFORGE_MTP_DRAFT_HEAD_BITS");
            }
            if (ds) {
                require(!deepseek_weights.text_packed_head && !deepseek_weights.has(key + ".weight"),
                        "DeepSeek head must only have packed storage");
                same_pack(*deepseek_weights.packed_projection(key));
            }
        }
    }
    unsetenv("VESPERFORGE_PACKED_HEAD");
    unsetenv("VESPERFORGE_DSV41_PACKED_HEAD");

    vf::Weights fallback;
    fallback.tensors.emplace(key + ".scales", mx::ones({n, k / 64}, mx::bfloat16));
    require(!fallback.prepare_text_packed_head_from_fd(key, fd, offset, n, k, "affine head"),
            "existing scales must block fd packing");
    fallback.tensors.clear();
    fallback.tensors.emplace(key + ".fast.weight", weight);
    require(!fallback.prepare_packed_head_from_fd(key, fd, offset, n, k, "fast head"),
            "stored fast weights must block fd packing during load");
    fallback.tensors.clear();
    fallback.tensors.emplace(key + ".weight", weight);
    require(!fallback.prepare_packed_head_from_fd(key, fd, offset, n, k, "resident head"),
            "existing weights must block fd packing");
    fallback.tensors.clear();

    for (uint16_t bits : {0x7fc0, 0x7f80, 0xff80}) {
        require(pwrite(fd, &bits, sizeof(bits), offset + off_t(head::kPackTileRows) * k * 2) ==
                    sizeof(bits), "write nonfinite value in tail tile");
        require(!fallback.prepare_packed_head_from_fd(key, fd, offset, n, k, "nonfinite head"),
                "nonfinite head must fall back");
    }
    bool rejected = false;
    try {
        (void)head::pack_from_fd(fd, SIZE_MAX - weight.nbytes() + 1, n, k, "overflowing head");
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "packed head offset overflow must be rejected before reading");

    const auto zeros = mx::zeros({n, k}, mx::bfloat16);
    mx::eval(zeros);
    write(zeros);
    require(!head::pack_from_fd(fd, offset, n, k, "zero head"), "all-zero head must fall back");
    constexpr uint16_t one = 0x3f80;
    require(pwrite(fd, &one, sizeof(one), offset) == sizeof(one), "write regular exponent");
    require(!fallback.prepare_text_packed_head_from_fd(key, fd, offset, n, k, "rare head"),
            "too many rare values must fall back");
    require(!fallback.packed_head, "fallback must leave packed storage empty");
    std::puts("PASS streamed_pack_parity (five arrays, row slices, fd fallbacks and Q3/Q4 drafts bit-exact)");
}

void streamed_pack_peak() {
    constexpr int n = 65536, k = 1024;
    const std::unique_ptr<FILE, decltype(&std::fclose)> file(std::tmpfile(), std::fclose);
    require(bool(file), "create peak fixture");
    {
        const std::vector<uint16_t> tile(head::kPackTileRows * k, 0x3e80);
        for (int row = 0; row < n; row += head::kPackTileRows) {
            require(std::fwrite(tile.data(), sizeof(uint16_t), tile.size(), file.get()) == tile.size(),
                    "write peak fixture tile");
        }
        require(std::fflush(file.get()) == 0, "flush peak fixture");
    }
    mx::synchronize();
    const size_t resident = mx::get_active_memory();
    mx::reset_peak_memory();
    const auto packed = head::pack_from_fd(fileno(file.get()), 0, n, k, "peak fixture");
    require(packed.has_value(), "peak fixture must pack");
    const size_t delta = mx::get_peak_memory() - resident;
    require(delta < packed->nbytes() + (24 << 20), "streamed pack exceeded its Metal peak budget");
    std::printf("PASS streamed_pack_peak packed=%zu peak_delta=%zu bytes\n", packed->nbytes(), delta);
}

array stock_project(const array& x, const array& weight) {
    if (auto out = stock::project(x, weight)) return *out;
    return mx::matmul(x, mx::transpose(weight));
}

constexpr std::array widths{1, 5, 8, 12, 16};

void non_trellis() {
    constexpr int n = 4096;
    constexpr int k = 5120;
    vf::Weights weights;
    const auto& weight = weights.tensors.emplace("head.weight", fixture(n, k, true)).first->second;
    const std::weak_ptr stock_storage(weight.data_shared_ptr());
    const size_t stock_bytes = weight.nbytes();
    unsetenv("VESPERFORGE_DSV41_PACKED_HEAD");
    require(!weights.has_trellis_weights(), "fixture must be non-Trellis");

    weights.tensors.emplace("embed.weight", weight);
    weights.prepare_packed_head("head");
    require(!weights.packed_head && weights.has("head.weight"), "tied head must stay stock");
    weights.tensors.erase("embed.weight");

    {
        const auto view = mx::slice(weight, {1, 0}, {n, k});
        mx::eval(view);
        require(view.id() != weight.id() && view.offset() != 0 &&
                view.buffer().raw_ptr() == weight.buffer().raw_ptr(),
                "expected an offset view of the head buffer");
        weights.tensors.emplace("mtp.embed.weight", view);
        weights.prepare_packed_head("head");
        require(!weights.packed_head && weights.has("head.weight"),
                "head with a shared embedding buffer must stay stock");
        weights.tensors.erase("mtp.embed.weight");
    }

    setenv("VESPERFORGE_DSV41_PACKED_HEAD", "0", 1);
    weights.prepare_packed_head("head");
    require(!weights.packed_head && weights.has("head.weight"), "ENV=0 must retain non-Trellis stock");
    unsetenv("VESPERFORGE_DSV41_PACKED_HEAD");
    mx::set_default_device(mx::Device::cpu);
    weights.prepare_packed_head("head");
    require(!weights.packed_head && weights.has("head.weight"), "CPU must retain non-Trellis stock");
    mx::set_default_device(mx::Device::gpu);

    const auto input = fixture(5, k, false);
    const auto expected = vf::dsv41::decode_linear(weights, input, "head", true);
    mx::eval(expected);
    weights.prepare_packed_head("head");
    require(weights.packed_head && !weights.has("head.weight") && stock_storage.expired(),
            "default must release the non-Trellis BF16 head buffer");
    const size_t packed_bytes = weights.packed_head->nbytes();
    require(packed_bytes * 100 >= stock_bytes * 75 && packed_bytes * 100 <= stock_bytes * 76,
            "packed non-Trellis head must save about 25 percent");
    same_bits(expected, vf::dsv41::decode_linear(weights, input, "head", true),
              "packed non-Trellis head changed Exact bits");

    const bool nax_available = mx::metal::is_nax_available();
    {
        const auto exact = vf::dsv41::decode_linear(weights, input, "head", false);
        same_bits(expected, exact, "Exact plan must keep SIMT even without exact lanes");
    }
    const vf::precision::Scope scope({.plan = vf::precision::c_ds41_prefill,
                                      .phase = vf::precision::Phase::prefill});
    for (const int rows : {2, 5, 16, 32}) {
        const auto x = fixture(rows, k, false);
        const bool use_nax = rows >= 5 && nax_available;
        mx::synchronize();
        const size_t resident = mx::get_active_memory();
        mx::reset_peak_memory();
        const auto actual = vf::dsv41::decode_linear(weights, x, "head", false);
        mx::eval(actual);
        mx::synchronize();
        require(mx::get_peak_memory() - resident < stock_bytes,
                "multi-row packed projection allocated a BF16 head");
        const auto reference = use_nax ? head::nax(*weights.packed_head, x)
                                       : head::simt(*weights.packed_head, x);
        same_bits(actual, reference, "Auto head dispatched an unexpected kernel");
        const auto verifier = vf::dsv41::decode_linear(weights, x, "head", false, 0, true);
        same_bits(mx::astype(reference, mx::bfloat16), verifier,
                  "Auto verifier head changed BF16 bits");
        same_bits(head::simt(*weights.packed_head, x),
                  vf::dsv41::decode_linear(weights, x, "head", true, 0, true),
                  "BF16 permission changed Exact lane bits");
    }
}

void text_head() {
    constexpr int n = 4096;
    constexpr int k = 5120;
    constexpr const char* key = "lm_head";
    vf::Weights weights;
    const auto& weight = weights.tensors.emplace("lm_head.weight", fixture(n, k, true)).first->second;
    const std::weak_ptr stock_storage(weight.data_shared_ptr());
    const auto input = fixture(32, k, false);
    const auto x = [&](int rows) { return mx::slice(input, {0, 0}, {rows, k}); };

    setenv("VESPERFORGE_PACKED_HEAD", "0", 1);
    weights.prepare_text_packed_head(key);
    require(!weights.packed_head, "generic ENV=0 must retain stock");
    unsetenv("VESPERFORGE_PACKED_HEAD");
    mx::set_default_device(mx::Device::cpu);
    weights.prepare_text_packed_head(key);
    require(!weights.packed_head, "generic CPU load must retain stock");
    const auto cpu_input = x(1);
    const auto cpu_expected = weights.linear(cpu_input, key);
    mx::eval(cpu_expected);
    mx::set_default_device(mx::Device::gpu);
    weights.tensors.emplace("embed_tokens.weight", weight);
    weights.prepare_text_packed_head(key);
    require(!weights.packed_head, "generic tied head must retain stock");
    weights.tensors.erase("embed_tokens.weight");
    weights.tensors.emplace("lm_head.scales", mx::ones({n, k / 64}, mx::bfloat16));
    weights.prepare_text_packed_head(key);
    require(!weights.packed_head, "generic quantized head must retain stock");
    weights.tensors.erase("lm_head.scales");

    constexpr std::array rows{1, 2, 4, 5, 8, 12, 16, 24, 32};
    std::vector<array> exact;
    for (int count : rows) exact.push_back(weights.linear(x(count), key, count > 1));
    mx::eval(exact);
    setenv("VESPERFORGE_MTP_DRAFT_HEAD_BITS", "3", 1);
    const auto draft = vf::flash_mtp::build_draft_head(weights, key, true, k);
    unsetenv("VESPERFORGE_MTP_DRAFT_HEAD_BITS");
    require(draft && draft->bits == 3, "expected a derived Q3 draft");
    const auto expected_draft = vf::flash_mtp::project_draft_head(*draft, x(1), false, false);
    mx::eval(expected_draft);

    weights.prepare_text_packed_head(key);
    require(weights.packed_head && weights.projection_rows(key) == n &&
            !weights.has("lm_head.weight") && stock_storage.expired(), "generic head did not release stock");
    const auto& packed = *weights.packed_head;
    for (size_t i = 0; i < rows.size(); ++i) {
        const int count = rows[i];
        const auto input_rows = x(count);
        same_bits(exact[i], weights.linear(input_rows, key, count > 1), "generic Exact bits changed");
        const auto expected = count >= 16 && mx::metal::is_nax_available()
            ? mx::astype(head::nax(packed, input_rows), mx::bfloat16) : head::simt(packed, input_rows);
        mx::synchronize();
        const auto resident = mx::get_active_memory();
        mx::reset_peak_memory();
        const auto auto_scores = weights.linear(input_rows, key);
        mx::eval(auto_scores);
        mx::synchronize();
        require(mx::get_peak_memory() - resident < size_t(n) * k * 2,
                "generic Auto allocated a BF16 head");
        if (count >= 16 && mx::metal::is_nax_available()) {
            require(mx::get_peak_memory() - resident == auto_scores.nbytes(),
                    "prewarmed generic Auto allocated more than the BF16 logits");
        }
        same_bits(expected, auto_scores, "generic Auto chose an unexpected projection");
    }
    same_bits(expected_draft, vf::flash_mtp::project_draft_head(*draft, x(1), false, false),
              "packing changed Q3 draft logits");
    mx::set_default_device(mx::Device::cpu);
    same_bits(cpu_expected, weights.linear(cpu_input, key), "generic CPU projection changed stock bits");
    mx::set_default_device(mx::Device::gpu);
    mx::synchronize();
    const auto active = mx::get_active_memory();
    weights.prepare_text_packed_head(key);
    mx::synchronize();
    require(mx::get_active_memory() == active, "generic packed prewarm changed live bytes");
}

void parity() {
    constexpr int n = 4096;
    constexpr int k = 5120;
    const auto weight = fixture(n, k, true);
    const auto inputs = fixture(64, k, false);
    vf::Weights weights;
    weights.tensors.emplace("proj.tq_words", mx::zeros({128, 8}, mx::uint32));
    weights.tensors.emplace("proj.tq_rscale", mx::ones({128}, mx::float32));
    weights.tensors.emplace("proj.tq_isign", mx::zeros({1, 4}, mx::uint32));
    weights.tensors.emplace("proj.tq_osign", mx::zeros({1, 4}, mx::uint32));
    const char* keys[] = {"proj"};
    const uint32_t codes[] = {static_cast<uint32_t>(vf::TrellisCode::T2)};
    weights.register_trellis_codes(keys, codes);
    weights.finalize_trellis();
    weights.tensors.emplace("head.weight", weight);

    unsetenv("VESPERFORGE_DSV41_PACKED_HEAD");
    require(head::enabled(), "default must enable packing");
    setenv("VESPERFORGE_DSV41_PACKED_HEAD", "0", 1);
    require(!head::enabled(), "ENV=0 must disable packing");
    weights.prepare_packed_head("head");
    require(!weights.packed_head && weights.has("head.weight"), "ENV=0 must retain stock");
    setenv("VESPERFORGE_DSV41_PACKED_HEAD", "1", 1);
    require(head::enabled(), "ENV=1 must enable packing");
    unsetenv("VESPERFORGE_DSV41_PACKED_HEAD");
    require(!head::pack(mx::zeros({n, k}, mx::bfloat16)), "all-zero weights must fall back");

    weights.tensors.emplace("affine.weight", mx::zeros({32, k / 8}, mx::uint32));
    weights.tensors.emplace("affine.scales", mx::ones({32, k / 64}, mx::bfloat16));
    weights.tensors.emplace("affine.biases", mx::zeros({32, k / 64}, mx::bfloat16));
    weights.prepare_packed_head("affine");
    require(!weights.packed_head && weights.has("affine.weight"), "affine head must stay stock");

    weights.prepare_packed_head("head");
    require(weights.packed_head && weights.packed_head_key == "head" && !weights.has("head.weight"),
            "default must replace eligible weights with the packed head");
    auto& packed = *weights.packed_head;
    require(packed.base > 0, "fixture needs a nonzero filler");
    for (const auto& slot : {packed.blocks, packed.rare_at, packed.rare_col,
                             packed.rare_bits, packed.params}) {
        require(slot.size() >= 8, "packed head kernel slots must use device buffers");
    }
    const auto row = mx::slice(inputs, {0, 0}, {1, k});
    {
        const auto exact = vf::dsv41::decode_linear(weights, row, "head", true);
        mx::eval(exact);
        require(exact.dtype() == mx::bfloat16, "Exact must keep BF16");
    }
    mx::synchronize();
    const size_t resident = mx::get_active_memory();
    for (int attempt = 0; attempt < 2; ++attempt) {
        head::prewarm(packed);
        mx::synchronize();
        require(mx::get_active_memory() == resident, "prewarm leaked live array memory");
    }

    const array p({0, n, k, packed.base, 0, 0, 0, 0, 0}, mx::uint32);
    packed.params = mx::slice(p, {1}, {9});
    mx::eval(packed.params);
    require(packed.params.offset() == 4u && packed.params.size() == 8, "expected a genuine 4-byte slice");
    same_bits(weight, head::unpack(packed), "host unpack changed BF16 bits");
    same_bits(weight, head::unpack_gpu(packed), "GPU unpack changed BF16 bits");

    for (int rows = 1; rows <= 33; ++rows) {
        const auto x = mx::slice(inputs, {0, 0}, {rows, k});
        std::printf("Exact parity rows=%d\n", rows);
        same_bits(stock_project(x, weight), head::project(packed, x, true),
                  "Exact SIMT changed BF16 GEMV bits");
        same_bits(vf::bailing::dense_linear_exact_metal(x, weight, mx::float32),
                  head::simt(packed, x, mx::float32), "Exact SIMT changed FP32 dense row bits");
    }
    constexpr int offset_rows = 24;
    const auto flat = fixture(1, offset_rows * k + 2, false);
    const auto sliced = mx::slice(mx::reshape(flat, {offset_rows * k + 2}), {2}, {offset_rows * k + 2});
    mx::eval(sliced);
    require(sliced.ndim() == 1 && sliced.offset() == 4u &&
            reinterpret_cast<uintptr_t>(sliced.data<uint16_t>()) % 16 == 4u,
            "expected a genuine 4-byte BF16 input slice");
    const auto x_offset = mx::reshape(sliced, {offset_rows, k});
    const auto x_aligned = array(sliced.data<uint16_t>(), {offset_rows, k}, mx::uint16);
    const auto aligned_bf16 = mx::view(x_aligned, mx::bfloat16);
    mx::eval(x_offset);
    require(x_offset.offset() == 4u, "reshape must retain the BF16 offset");
    same_bits(stock_project(aligned_bf16, weight), head::simt(packed, x_offset),
              "SIMT changed Exact bits for a 4-byte input slice");
    same_bits(head::simt(packed, aligned_bf16, mx::float32), head::simt(packed, x_offset, mx::float32),
              "SIMT changed FP32 bits for a 4-byte input slice");

    auto poisoned = fixture(24, k, false);
    auto* poison = poisoned.data<uint16_t>();
    constexpr std::array nonfinite_rows{1, 9, 17};
    poison[nonfinite_rows[0] * k + 9] = 0x7fc0;
    poison[nonfinite_rows[1] * k + 9] = 0x7f80;
    poison[nonfinite_rows[2] * k + 9] = 0xff80;
    for (const auto dtype : {mx::bfloat16, mx::float32}) {
        const auto result = head::simt(packed, poisoned, dtype);
        const auto clean = head::simt(packed, mx::slice(inputs, {0, 0}, {24, k}), dtype);
        mx::eval(result, clean);
        for (int m = 0; m < poisoned.shape(0); ++m) {
            const auto actual = mx::slice(result, {m, 0}, {m + 1, n});
            if (std::find(nonfinite_rows.begin(), nonfinite_rows.end(), m) == nonfinite_rows.end()) {
                same_bits(mx::slice(clean, {m, 0}, {m + 1, n}), actual, "nonfinite input crossed rows");
            } else {
                const auto solo = head::simt(packed, mx::slice(poisoned, {m, 0}, {m + 1, k}), dtype);
                same_bits(solo, actual, "nonfinite input changed with batch width");
                const auto values = mx::astype(actual, mx::float32);
                mx::eval(values);
                const auto* p = values.data<float>();
                const bool expect_nan = m == nonfinite_rows[0];
                require(std::all_of(p, p + n, [expect_nan](float value) {
                    return expect_nan ? std::isnan(value) : std::isinf(value);
                }), "nonfinite row did not exercise the expected values");
            }
        }
    }

    const auto x = mx::slice(inputs, {0, 0}, {1, k});
    mx::set_default_device(mx::Device::cpu);
    require(!head::pack(weight), "CPU load must retain stock");
    same_bits(head::project(packed, x, false), stock_project(x, weight),
              "CPU fallback changed stock bits");
    mx::set_default_device(mx::Device::gpu);
    if (mx::metal::is_nax_available()) {
        same_bits(head::nax(packed, aligned_bf16), head::nax(packed, x_offset),
                  "NAX changed bits for a 4-byte input slice");
        same_bits(mx::astype(head::nax(packed, aligned_bf16), mx::bfloat16),
                  head::nax(packed, x_offset, mx::bfloat16),
                  "BF16 NAX changed bits for a 4-byte input slice");
        const auto wide = head::nax(packed, inputs);
        require(wide.dtype() == mx::float32, "NAX must return FP32");
        const auto reference = mx::matmul(mx::astype(inputs, mx::float32),
                                           mx::transpose(mx::astype(weight, mx::float32)));
        require(mx::allclose(wide, reference, 0.0001, 0.000001).item<bool>(),
                "NAX fragment lanes must match FP32 reference");
        for (int rows = 1; rows <= 33; ++rows) {
            const auto narrow = mx::slice(inputs, {0, 0}, {rows, k});
            same_bits(mx::slice(wide, {0, 0}, {rows, n}), head::nax(packed, narrow),
                      "NAX output depends on batch width");
            same_bits(mx::astype(head::nax(packed, narrow), mx::bfloat16),
                      head::nax(packed, narrow, mx::bfloat16),
                      "BF16 NAX changed cast bits");
        }
        same_bits(mx::slice(wide, {0, 0}, {48, n}),
                  head::nax(packed, mx::slice(inputs, {0, 0}, {48, k})),
                  "NAX output changed in the last partial 32-row tile");
        for (const int row : {0, 4, 7, 11, 15, 16, 23, 31, 32, 47, 63}) {
            const auto single = mx::slice(inputs, {row, 0}, {row + 1, k});
            same_bits(mx::slice(wide, {row, 0}, {row + 1, n}), head::nax(packed, single),
                      "NAX output depends on row position");
        }
        const auto result = head::nax(packed, poisoned);
        const auto bf16 = head::nax(packed, poisoned, mx::bfloat16);
        same_bits(mx::astype(result, mx::bfloat16), bf16, "BF16 NAX changed nonfinite cast bits");
        const auto clean_bf16 = head::nax(packed, inputs, mx::bfloat16);
        for (int m = 0; m < poisoned.shape(0); ++m) {
            const auto actual = mx::slice(result, {m, 0}, {m + 1, n});
            if (std::find(nonfinite_rows.begin(), nonfinite_rows.end(), m) == nonfinite_rows.end()) {
                same_bits(mx::slice(wide, {m, 0}, {m + 1, n}), actual,
                          "NAX nonfinite input crossed rows");
                same_bits(mx::slice(clean_bf16, {m, 0}, {m + 1, n}),
                          mx::slice(bf16, {m, 0}, {m + 1, n}),
                          "BF16 NAX nonfinite input crossed rows");
            } else {
                const auto solo = head::nax(packed, mx::slice(poisoned, {m, 0}, {m + 1, k}));
                mx::eval(solo, actual);
                const auto* expected = solo.data<float>();
                const auto* values = actual.data<float>();
                for (int i = 0; i < n; ++i) {
                    require(!std::isfinite(values[i]) &&
                            (std::isnan(expected[i]) ? std::isnan(values[i]) : values[i] == expected[i]),
                            "NAX nonfinite row changed with batch width");
                }
            }
        }
    }
    for (const int tail_k : {128, 256, 384}) {
        constexpr int tail_n = 256;
        const auto tail_w = fixture(tail_n, tail_k, true);
        const auto tail_in = fixture(33, tail_k, false);
        const auto tail_packed = head::pack(tail_w).value();
        for (int rows = 1; rows <= 33; ++rows) {
            const auto tx = mx::slice(tail_in, {0, 0}, {rows, tail_k});
            const auto ref_fp32 = vf::bailing::dense_linear_exact_metal(tx, tail_w, mx::float32);
            setenv("VESPERFORGE_PACKED_HEAD_SIMT_FAST", "0", 1);
            const auto base_bf16 = head::simt(tail_packed, tx, mx::bfloat16);
            const auto base_fp32 = head::simt(tail_packed, tx, mx::float32);
            setenv("VESPERFORGE_PACKED_HEAD_SIMT_FAST", "1", 1);
            const auto fast_bf16 = head::simt(tail_packed, tx, mx::bfloat16);
            const auto fast_fp32 = head::simt(tail_packed, tx, mx::float32);
            unsetenv("VESPERFORGE_PACKED_HEAD_SIMT_FAST");
            same_bits(base_bf16, fast_bf16, "staged SIMT changed BF16 tail bits");
            same_bits(ref_fp32, base_fp32, "stock SIMT changed FP32 tail bits");
            same_bits(ref_fp32, fast_fp32, "staged SIMT changed FP32 tail bits");
        }
    }
    for (const int tail_k : {1152, 1280, 1408}) {
        constexpr int tail_n = 1024;
        const auto tail_w = fixture(tail_n, tail_k, true);
        const auto tail_in = fixture(24, tail_k, false);
        const auto tail_packed = head::pack(tail_w).value();
        for (const int rows : {1, 4, 6, 12, 16, 18, 24}) {
            const auto tx = mx::slice(tail_in, {0, 0}, {rows, tail_k});
            const auto ref_bf16 = stock_project(tx, tail_w);
            setenv("VESPERFORGE_PACKED_HEAD_SIMT_FAST", "1", 1);
            const auto fast_bf16 = head::simt(tail_packed, tx, mx::bfloat16);
            unsetenv("VESPERFORGE_PACKED_HEAD_SIMT_FAST");
            same_bits(ref_bf16, fast_bf16, "staged SIMT changed BF16 stock_project tail bits");
        }
    }
    std::puts("PackedHead parity passed");
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return (v[v.size() / 2 - 1] + v[v.size() / 2]) / 2.0;
}

void bench() {
    setenv("VESPERFORGE_DSV41_PACKED_HEAD", "1", 1);
    require(mx::metal::is_nax_available(), "benchmark requires NAX");
    constexpr int n = 129280;
    constexpr int k = 5120;
    const auto weight = fixture(n, k, true);
    const auto packed = head::pack(weight).value();
    const auto slots = [&] {
        return std::array{packed.blocks, packed.rare_at, packed.rare_col, packed.rare_bits, packed.params};
    };
    for (const auto& slot : slots()) require(slot.size() >= 8, "kernel slot too small");
    auto before = mx::get_active_memory();
    {
        auto stock_only = fixture(n, k, true);
        mx::eval(stock_only);
        require(mx::get_active_memory() - before == stock_only.nbytes(), "stock residency mismatch");
    }
    mx::synchronize();
    std::printf("synthetic full-size head stock=%zu B packed=%zu B saved=%zu B\n",
                weight.nbytes(), packed.nbytes(), weight.nbytes() - packed.nbytes());
    auto compare = [&](int rows, const char* name, const auto& candidate) {
        const auto x = fixture(rows, k, false);
        mx::eval(stock_project(x, weight), candidate(x));
        std::array<std::vector<double>, 2> samples;
        for (int cycle = 0; cycle < 8; ++cycle) {
            for (const int lane : {0, 1, 1, 0}) {
                const auto start = std::chrono::steady_clock::now();
                mx::eval(lane == 0 ? stock_project(x, weight) : candidate(x));
                const auto end = std::chrono::steady_clock::now();
                samples[lane].push_back(std::chrono::duration<double, std::milli>(end - start).count());
            }
        }
        const double a = median(samples[0]);
        const double b = median(samples[1]);
        std::printf("%s NB=%d stock=%.3f ms packed=%.3f ms speedup=%.3fx change=%+.2f%%\n",
                    name, rows, a, b, a / b, (b / a - 1) * 100);
    };
    for (const int rows : widths) {
        compare(rows, "NAX", [&](const array& x) { return head::nax(packed, x); });
    }
    for (const int rows : widths) {
        const auto x = fixture(rows, k, false);
        same_bits(stock_project(x, weight), head::simt(packed, x),
                  "full-size Exact SIMT changed BF16 GEMV bits");
        compare(rows, "SIMT", [&](const array& x) { return head::simt(packed, x); });
    }
}

void bench_simt() {
    struct BenchGroup {
        const char* tag;
        int n;
        int k;
        mx::Dtype dtype;
        std::vector<int> rows;
    };
    const std::vector<BenchGroup> groups{
        {"vocab129k_k5120_bf16", 129280, 5120, mx::bfloat16, {1, 4, 6, 12, 18, 24}},
        {"vocab248k_k2048_bf16", 248320, 2048, mx::bfloat16, {1, 4, 16}},
        {"vocab157k_k5120_fp32", 157184, 5120, mx::float32, {16}},
    };
    setenv("VESPERFORGE_DSV41_PACKED_HEAD", "1", 1);
    std::puts("cell,n,k,dtype,rows,arm_a_ms,arm_b_ms,speedup,change_pct,delta_peak_bytes");
    for (const auto& g : groups) {
        const auto weight = fixture(g.n, g.k, true);
        const auto packed = head::pack(weight).value();
        for (const int rows : g.rows) {
            const auto x = fixture(rows, g.k, false);
            mx::eval(x);
            setenv("VESPERFORGE_PACKED_HEAD_SIMT_FAST", "0", 1);
            const auto ref = head::simt(packed, x, g.dtype);
            mx::eval(ref);
            setenv("VESPERFORGE_PACKED_HEAD_SIMT_FAST", "1", 1);
            const auto cand = head::simt(packed, x, g.dtype);
            mx::eval(cand);
            same_bits(ref, cand, "SIMT A/B output mismatch");

            mx::synchronize();
            setenv("VESPERFORGE_PACKED_HEAD_SIMT_FAST", "0", 1);
            mx::reset_peak_memory();
            {
                auto out = head::simt(packed, x, g.dtype);
                mx::eval(out);
            }
            mx::synchronize();
            const size_t peak_a = mx::get_peak_memory();

            setenv("VESPERFORGE_PACKED_HEAD_SIMT_FAST", "1", 1);
            mx::reset_peak_memory();
            {
                auto out = head::simt(packed, x, g.dtype);
                mx::eval(out);
            }
            mx::synchronize();
            const size_t peak_b = mx::get_peak_memory();
            const int64_t delta_peak = int64_t(peak_b) - int64_t(peak_a);

            std::array<std::vector<double>, 2> samples;
            for (int cycle = 0; cycle < 8; ++cycle) {
                for (const int lane : {0, 1, 1, 0}) {
                    setenv("VESPERFORGE_PACKED_HEAD_SIMT_FAST", lane == 0 ? "0" : "1", 1);
                    const auto start = std::chrono::steady_clock::now();
                    auto out = head::simt(packed, x, g.dtype);
                    mx::eval(out);
                    const auto end = std::chrono::steady_clock::now();
                    samples[lane].push_back(
                        std::chrono::duration<double, std::milli>(end - start).count());
                }
            }
            const double a = median(samples[0]);
            const double b = median(samples[1]);
            const char* dtype_name = g.dtype == mx::float32 ? "fp32" : "bf16";
            std::printf("%s_r%d,%d,%d,%s,%d,%.4f,%.4f,%.4f,%+.2f,%lld\n",
                        g.tag, rows, g.n, g.k, dtype_name, rows, a, b, a / b,
                        (a / b - 1.0) * 100.0, static_cast<long long>(delta_peak));
            std::fflush(stdout);
        }
    }
    unsetenv("VESPERFORGE_PACKED_HEAD_SIMT_FAST");
}

}  // namespace

int main(int argc, char** argv) {
    mx::set_default_device(mx::Device::gpu);
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--bench") bench();
        else if (argc == 2 && std::string_view(argv[1]) == "--bench-simt") bench_simt();
        else {
            streamed_pack_parity();
            streamed_pack_peak();
            parity();
            non_trellis();
            text_head();
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
