// Qwen4-35B-A3B and Flash-Next decode and prefill work, on synthetic
// tensors at the real widths (GPU).
//
//   bench [--layers L] [--ctx N] [--ticks T]   decode tick time at widths 1, 2 and 4
//     (any mode) [--pattern GGGQ] [--ple-layer 1]: layer kinds cycle through the pattern
//     (G GDN, Q QSA); --ple-layer -1 drops the PLE layer. Per-kind costs: --pattern G / Q.
//   bench-mtp [--layers L] [--ctx N] [--ticks T]  batched MTP verification step time, W = 1, 2, 4
//   all                                      run the correctness suite (default)
//   spec-draft                                 compare single-lane MTP with and without prediction
//   wide-spec                                  compare accepted, rejected and failed wide steps
//   wide-qsa                                   compare wide QSA with pair selection and per-row attention
//   copy-draft                                 copy rows (4, 6, 8) against pair-only verification
//   mtp-nonfinite [--layers L] [--ctx N]        non-finite lane rollback and sibling isolation
//   mtp [--layers L] [--ctx N]                 batched MTP verification == one-lane verification
//   narrow-tail                                 a shrinking MTP batch builds no Metal pipeline
//   inflight-draft [--geometry a3b|80b]         a draft keeps head buffers that a running command holds
//   qsa [--layers L] [--ctx N]                 cross-lane sparse QSA decode == one-lane (kernels + ticks)
//   seg [--geometry a3b|80b]                   NAX prefill MoE shared-tile route == stock (M5)
//   qmv [--ticks T]                             row-exact QMV tile shapes: 0-ULP and timing
//
// c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" -isystem "$MLX_ROOT/include/metal_cpp" \
//   native/deepseek41.cpp native/bailing.cpp tests/native_flash_batch_mtp.cpp -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//   -framework Foundation -framework Metal -o target/native_flash_batch_mtp

#include "text.cpp"
#include "flash_fixture.hpp"
#include "metal_pipeline_counter.hpp"

#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <sys/wait.h>
#include <vector>

// text.cpp reads image rows through the vision library; this test feeds text only.
const mlx::core::array& vf_vision_embedding_array(const void*) {
    throw std::logic_error("no vision embeddings in this test");
}

namespace {
using namespace vf::flash_test;
using vf::flash_test::normal;

int trunk_layers = 8;
// Copy steps from here cross from dense to sparse QSA rows inside one step.
constexpr int flash_mtp_sparse_context = vf::flash_mtp::pair_dense_limit - 6;
// Layer kinds cycle through `layer_pattern` (G: GDN, Q: QSA); `ple_index` < 0 drops PLE.
std::string layer_pattern = "GGGQ";
int ple_index = 1;
bool is_qsa(int i) { return layer_pattern[i % layer_pattern.size()] == 'Q'; }

void build_model(vf::Model& model, const Geo& g) {
    build_flash_model(model, g, trunk_layers, layer_pattern, ple_index);
}

// ----------------------------------------------------------------------------------------
// Decode tick bench: L-layer A3B trunk, four lanes prefilled to `ctx` tokens.

using Clock = std::chrono::steady_clock;

// With `low_tokens`, only the scores of the smallest draft shortlist can win a greedy readout.
void* make_model(const Geo& g, bool mtp, bool mxfp4 = false, bool low_tokens = false) {
    std::vector<uint8_t> plan;
    for (int i = 0; i < trunk_layers; ++i) {
        plan.push_back(static_cast<uint8_t>((is_qsa(i) ? 0 : 1) | (i == ple_index ? 2 : 0)));
    }
    void* handle = nullptr;
    ok(vf_text_model_new(plan.data(), plan.size(), eos_token, g.top_k, true, 64, 8, 0, false, false, &handle,
                         error_buffer, sizeof(error_buffer)), "model");
    auto& model = *static_cast<vf::Model*>(handle);
    vf_text_flash_batch_defaults(handle);
    build_model(model, g);
    if (low_tokens) {
        for (const auto* suffix : {".scales", ".biases"}) {
            auto& tensor = model.weights.tensors.at(std::string(vf::head_name) + suffix);
            auto low = mx::slice(tensor, {0, 0}, {vf::flash_mtp::shortlist_a, tensor.shape(1)});
            auto high = mx::zeros({vf::vocabulary - vf::flash_mtp::shortlist_a, tensor.shape(1)}, tensor.dtype());
            tensor = mx::concatenate({low, high}, 0);
            mx::eval(tensor);
        }
    }
    if (mxfp4) {
        constexpr auto projection = "mtp.fc_embedding";
        for (const auto* suffix : {".weight", ".scales", ".biases"}) {
            model.weights.tensors.erase(std::string(projection) + suffix);
        }
        model.weights.overrides.erase(projection);
        std::vector<uint8_t> blocks(size_t(g.hidden) * (g.hidden / 32) * 17, 0x91);
        for (size_t i = 0; i < blocks.size(); i += 17) blocks[i] = 118;
        std::unique_ptr<FILE, decltype(&std::fclose)> file(std::tmpfile(), std::fclose);
        if (!file || std::fwrite(blocks.data(), 1, blocks.size(), file.get()) != blocks.size() ||
            std::fflush(file.get()) != 0) {
            throw std::runtime_error("could not write the GGUF MXFP4 head tensor");
        }
        const int32_t shape[]{g.hidden, g.hidden};
        const vf::gguf::Transform transform{};
        ok(vf_gguf_load_tensor(handle, fileno(file.get()), 0, 39, shape, 2, shape, 2,
                               &transform, "mtp.fc_embedding.weight", error_buffer, sizeof(error_buffer)),
           "load GGUF MXFP4 head projection");
    }
    if (mtp) {
        ok(vf_text_mtp_request(handle, error_buffer, sizeof(error_buffer)), "mtp request");
    }
    ok(vf_text_model_check(handle, error_buffer, sizeof(error_buffer)), "model check");
    return handle;
}

int run_bench(const Geo& g, int ctx, int ticks) {
    mx::set_default_device(mx::Device::gpu);
    mx::set_cache_limit(size_t{512} << 20);
    auto* handle = make_model(g, false);
    std::vector<float> logits(vf::vocabulary);
    std::vector<void*> sessions;
    std::vector<uint32_t> tokens;
    std::vector<int> at;
    for (int lane = 0; lane < 4; ++lane) {
        void* s = nullptr;
        ok(vf_text_session_new_bounded(handle, ctx + 4096, &s, error_buffer, sizeof(error_buffer)), "session");
        const auto ids = prompt(ctx - 37 * lane, 10 + lane);
        tokens.push_back(prefill(s, ids, logits));
        at.push_back(static_cast<int>(ids.size()));
        sessions.push_back(s);
    }
    std::printf("   layers %d, ctx %d, prefilled\n", trunk_layers, ctx);
    std::vector<int> widths{1, 2, 4};
    if (const auto* only = std::getenv("W125_WIDTH")) {
        widths = {std::atoi(only)};
    }
    for (int width : widths) {
        std::printf("   start W=%d\n", width);
        double total = 0, cpu = 0;
        for (int step = 0; step < ticks + 3; ++step) {
            const auto t0 = Clock::now();
            const auto c0 = std::clock();
            if (width == 1) {
                // Device argmax only (no host copy of the logits), as the CLI decodes.
                uint32_t next = 0;
                const auto pos = positions(at[0], 1);
                ok(vf_text_decode_p(sessions[0], &tokens[0], pos.data(), 1, nullptr, 0, nullptr, vf::vocabulary,
                                    &next, vf::precision::exact, nullptr, error_buffer, sizeof(error_buffer)),
                   "decode");
                tokens[0] = next;
                ++at[0];
            } else {
                std::vector<vf::DecodeLane> lanes;
                for (int lane = 0; lane < width; ++lane) {
                    lanes.push_back({static_cast<vf::Session*>(sessions[lane]), tokens[lane], at[lane]});
                }
                std::vector<uint32_t> next(width);
                // Device argmax only (no host margins), as the CLI decodes.
                ok(vf_flash_decode_batch_p(lanes.data(), width, next.data(), nullptr, vf::precision::exact,
                                           nullptr, error_buffer, sizeof(error_buffer)), "batch decode");
                for (int lane = 0; lane < width; ++lane) {
                    tokens[lane] = next[lane];
                    ++at[lane];
                }
            }
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            if (step >= 3) {
                total += ms;
                cpu += 1000.0 * double(std::clock() - c0) / CLOCKS_PER_SEC;
            }
        }
        const double per = total / ticks;
        std::printf("   W=%d: %.3f ms/tick (cpu %.3f), %.1f tok/s\n", width, per, cpu / ticks,
                    1000.0 * width / per);
    }
    for (auto* s : sessions) vf_text_session_free(s);
    vf_text_model_free(handle);
    return 0;
}

// ----------------------------------------------------------------------------------------
// Row-exact QMV tile shapes: every (rows per tile, outputs per SIMD group) pair returns the
// same bits as the one-row M=1 QMV; time each at the A3B projection shapes.

template<int Group, int Bits>
Array qmv_tile(const Array& x, const Array& w, const Array& scales, const Array& biases,
               int rows_per_tile, int rps) {
    static std::map<int, mx::fast::CustomKernelFunction> kernels;
    auto it = kernels.find(0);
    if (it == kernels.end()) {
        auto code = std::string("#define ROW_EXACT_UNROLL\n") + vf::omlx_row_exact_qmv::header;
        const auto set = [&code](std::string_view key, int value) {
            code.replace(code.find(key), key.size(), std::to_string(value));
        };
        set("__BITS__", Bits);
        set("__GS__", Group);
        set("__FAST__", 1);
        it = kernels.emplace(0, mx::fast::metal_kernel("w125_qmv_tile_b" + std::to_string(Bits) + "_g" +
            std::to_string(Group), {"x", "w", "scales", "biases"}, {"y"},
            vf::omlx_row_exact_qmv::source, code, true)).first;
    }
    const int rows = x.shape(0), n = w.shape(0);
    return it->second({x, w, scales, biases}, {{rows, n}}, {x.dtype()},
        {32, 2 * (rows / rows_per_tile), n / (2 * rps)}, {32, 2, 1},
        {{"T", x.dtype()}, {"K_SIZE", x.shape(1)}, {"N_SIZE", n},
         {"ROWS", rows_per_tile}, {"RPS", rps}},
        std::nullopt, false, {})[0];
}

template<int Group, int Bits>
void qmv_shape(const char* label, int n, int k, int reps) {
    Weights w;
    affine(w, "p", {n, k}, Group, Bits, 7, 0.02f);
    const auto& packed = w.get("p.weight");
    const auto& sc = w.get("p.scales");
    const auto& bi = w.get("p.biases");
    const double mib = (packed.nbytes() + sc.nbytes() + bi.nbytes()) / 1048576.0;
    std::printf("   %s [%d x %d] q%d/g%d %.1f MiB\n", label, n, k, Bits, Group, mib);
    for (int rows : {1, 2, 4, 8}) {
        auto x = normal({rows, k}, 40 + rows, 1.0f);
        // Reference: each row alone through the one-row tile.
        std::vector<Array> singles;
        for (int r = 0; r < rows; ++r) {
            singles.push_back(qmv_tile<Group, Bits>(mx::contiguous(mx::slice(x, {r, 0}, {r + 1, k})),
                                                     packed, sc, bi, 1, 4));
        }
        auto reference = mx::concatenate(singles, 0);
        mx::eval(reference);
        for (int rpt : {1, 2, 4, 8}) {
            if (rpt > rows || rows % rpt) continue;
            for (int rps : {1, 2, 4}) {
                if (n % (2 * rps)) continue;
                auto y = qmv_tile<Group, Bits>(x, packed, sc, bi, rpt, rps);
                mx::eval(y);
                CHECK(mismatches(y, reference) == 0, "%s rows %d tile %d rps %d differs", label, rows, rpt, rps);
                std::vector<Array> outs;
                const auto t0 = Clock::now();
                for (int i = 0; i < reps; ++i) {
                    outs.push_back(qmv_tile<Group, Bits>(x, packed, sc, bi, rpt, rps));
                }
                mx::eval(outs);
                const double us = 1000.0 * std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / reps;
                std::printf("     rows %d tile %d rps %d: %8.1f us  %6.1f GB/s\n", rows, rpt, rps, us,
                            mib * 1.048576 / us * 1000.0);
            }
        }
    }
}

void run_qmv(int reps) {
    mx::set_default_device(mx::Device::gpu);
    qmv_shape<64, 8>("gdn in_proj_qkv", 8192, 2048, reps);
    qmv_shape<64, 8>("gdn out_proj", 2048, 4096, reps);
    qmv_shape<64, 6>("lm_head", 248320, 2048, std::max(1, reps / 10));
}

// ----------------------------------------------------------------------------------------
// Batched MTP verification: W lanes in one pass equal W one-lane verifications bit for bit
// (committed tokens, counts and head drafts), under forced accept and reject patterns, and
// the trunk state after the batch equals the state after the one-lane steps (plain decodes
// that follow produce identical logits).

int run_mtp(const Geo& g, int prompt_len, bool mxfp4 = false) {
    mx::set_default_device(mx::Device::gpu);
    mx::set_cache_limit(size_t{512} << 20);
    auto* handle = make_model(g, true, mxfp4);
    auto& model = *static_cast<vf::Model*>(handle);
    const auto routes = vf::flash_moe_routes(model);
    CHECK(routes.find("flash_decode_moe=eligible(") != std::string::npos &&
          routes.find("shared_expert=eligible(") != std::string::npos,
          "fused MoE capability summary differs: %s", routes.c_str());
    CHECK(mx::metal::is_nax_available() || routes.find("flash_prefill_seg=non-NAX(") != std::string::npos,
          "non-NAX fallback missing from capability summary: %s", routes.c_str());
    const auto bank = model.layers.front().prefix + ".mlp.switch_mlp.gate_proj";
    model.weights.modes.emplace(bank, vf::QuantMode::mxfp4);
    CHECK(vf::flash_moe_routes(model).find("mxfp4(1)") != std::string::npos,
          "MXFP4 fallback missing from capability summary");
    model.weights.modes.erase(bank);
    auto& quant = model.weights.overrides.at(bank);
    const int saved_bits = quant.bits;
    quant.bits = 7;
    CHECK(vf::flash_moe_routes(model).find("unsupported_bits(1)") != std::string::npos,
          "unsupported bit width missing from capability summary");
    quant.bits = saved_bits;
    if (mxfp4) {
        CHECK(model.flash_mtp && model.weights.mode("mtp.fc_embedding") == vf::QuantMode::mxfp4,
              "GGUF MXFP4 must survive MTP model validation");
    }
    const auto fast_weight = model.layers.front().prefix + ".mlp.shared_expert.gate_proj.fast.weight";
    model.weights.tensors.emplace(fast_weight, Array(0));
    model.weights.has_fast_hot_weights = true;
    const auto shared_proj = model.layers.front().prefix + ".mlp.shared_expert.gate_proj";
    const bool fast_enabled = [&] {
        const vf::DecodeHotWeightsScope hot(model.weights, true, 1, true);
        return model.weights.has_fast(shared_proj);
    }();
    const auto fast_routes = vf::flash_moe_routes(model);
    CHECK((fast_routes.find("fast_weights(1)") != std::string::npos) == fast_enabled,
          "shared expert capability did not reflect fast weights: %s", fast_routes.c_str());
    CHECK(!model.weights.has_fast(shared_proj), "route diagnostics leaked decode-hot state");
    model.weights.tensors.erase(fast_weight);
    model.weights.has_fast_hot_weights = false;
    const int vocab = vf::vocabulary;
    std::vector<float> logits(vocab), other(vocab);
    constexpr int lanes_max = 4, steps = 6, greedy_len = 2 * steps + 4;
    std::vector<std::vector<uint32_t>> ids, greedy;
    std::vector<void*> single, batch;
    std::vector<uint32_t> draft_single, draft_batch;
    std::vector<int> P;
    for (int lane = 0; lane < lanes_max; ++lane) {
        ids.push_back(prompt(prompt_len - 61 * lane, 50 + lane));
        P.push_back(static_cast<int>(ids.back().size()));
        void* plain = nullptr;
        ok(vf_text_session_new_bounded(handle, prompt_len + 256, &plain, error_buffer, sizeof(error_buffer)), "session");
        std::vector<uint32_t> seq{prefill(plain, ids.back(), logits)};
        for (int i = 0; i + 1 < greedy_len; ++i) {
            seq.push_back(decode(plain, seq.back(), P.back() + i, logits));
        }
        vf_text_session_free(plain);
        greedy.push_back(seq);
        for (auto* set : {&single, &batch}) {
            void* s = nullptr;
            ok(vf_text_session_new_bounded(handle, prompt_len + 256, &s, error_buffer, sizeof(error_buffer)), "session");
            ok(vf_text_mtp_enable(s, error_buffer, sizeof(error_buffer)), "mtp enable");
            CHECK(prefill(s, ids.back(), logits) == seq[0], "lane %d MTP seed", lane);
            uint32_t d = 0;
            ok(vf_text_mtp_draft(s, seq[0], &d, error_buffer, sizeof(error_buffer)), "draft");
            set->push_back(s);
            (set == &single ? draft_single : draft_batch).push_back(d);
        }
        CHECK(draft_single.back() == draft_batch.back(), "lane %d first draft", lane);
    }
    std::printf("   %d lanes prefilled (%d..%d tokens), greedy references ready\n", lanes_max,
                P.back(), P.front());

    // Widths cycle through 4, 2, 3, 1 over disjoint lane subsets; accept patterns vary per lane.
    std::vector<int> index(lanes_max, 0);
    const std::vector<std::vector<int>> schedule{{0, 1, 2, 3}, {1, 3}, {0, 2, 3}, {2}, {0, 1, 2, 3}, {3, 0}};
    int accepted = 0, rejected = 0;
    for (int step = 0; step < steps; ++step) {
        const auto& active = schedule[step % schedule.size()];
        std::vector<vf::MtpLane> lanes;
        std::vector<vf::MtpStep> expect;
        for (size_t k = 0; k < active.size(); ++k) {
            const int lane = active[k];
            const int at = index[lane];
            const bool accept = ((step + lane) % 3) != 1;
            const uint32_t tok0 = greedy[lane][at];
            const uint32_t draft1 = accept ? greedy[lane][at + 1] : (greedy[lane][at + 1] + 7) % 248000;
            vf::MtpStep one{};
            ok(vf_text_verify_mtp2(single[lane], tok0, draft1, P[lane] + at, 2, &one, nullptr, vocab, 0, nullptr,
                                   error_buffer, sizeof(error_buffer)), "single verify");
            CHECK(one.count == (accept ? 2u : 1u), "single count lane %d", lane);
            CHECK(one.tokens[0] == greedy[lane][at + 1], "single token lane %d", lane);
            expect.push_back(one);
            lanes.push_back({static_cast<vf::Session*>(batch[lane]), tok0, draft1, P[lane] + at});
            (accept ? accepted : rejected)++;
        }
        std::vector<vf::MtpStep> got(lanes.size());
        const auto fused_before = vf::flash_batch_counts.fused_moe_layers_by_width[active.size()];
        ok(vf_flash_verify_mtp2_batch(lanes.data(), lanes.size(), got.data(), 0, nullptr, error_buffer,
                                      sizeof(error_buffer)), "batch verify");
        if (active.size() > 1) {
            uint64_t counts[15];
            vf_flash_batch_counts(counts);
            CHECK(counts[10 + active.size()] - fused_before == size_t(trunk_layers),
                  "width %zu did not count each fused verify layer", active.size());
        }
        for (size_t k = 0; k < active.size(); ++k) {
            const int lane = active[k];
            CHECK(got[k].count == expect[k].count && got[k].tokens[0] == expect[k].tokens[0] &&
                  got[k].tokens[1] == expect[k].tokens[1] && got[k].draft == expect[k].draft,
                  "width %zu step %d lane %d: batch {%u,%u,n%u,d%u} vs single {%u,%u,n%u,d%u}",
                  active.size(), step, lane, got[k].tokens[0], got[k].tokens[1], got[k].count, got[k].draft,
                  expect[k].tokens[0], expect[k].tokens[1], expect[k].count, expect[k].draft);
            index[lane] += static_cast<int>(expect[k].count);
        }
    }
    // Timing (free-running drafts): W=4 batched verification against four one-lane ones.
    if (std::getenv("W125_MTP_TIMING")) {
        // Fresh sessions: the state checks below keep their own comparison.
        std::vector<void*> ta, tb;
        for (int lane = 0; lane < lanes_max; ++lane) {
            for (auto* set : {&ta, &tb}) {
                void* x = nullptr;
                ok(vf_text_session_new_bounded(handle, prompt_len + 512, &x, error_buffer, sizeof(error_buffer)), "session");
                ok(vf_text_mtp_enable(x, error_buffer, sizeof(error_buffer)), "mtp enable");
                prefill(x, ids[lane], logits);
                uint32_t d = 0;
                ok(vf_text_mtp_draft(x, greedy[lane][0], &d, error_buffer, sizeof(error_buffer)), "draft");
                set->push_back(x);
            }
        }
        const int reps = 12;
        for (int mode = 0; mode < 2; ++mode) {
            auto& set = mode ? tb : ta;
            std::vector<uint32_t> tok(lanes_max), draft(lanes_max);
            std::vector<int> pos(lanes_max);
            for (int lane = 0; lane < lanes_max; ++lane) {
                tok[lane] = greedy[lane][0];
                pos[lane] = P[lane];
                draft[lane] = greedy[lane][1];
            }
            double total = 0;
            int committed = 0;
            for (int rep = 0; rep < reps; ++rep) {
                const auto t0 = Clock::now();
                std::vector<vf::MtpStep> out(lanes_max);
                if (mode) {
                    std::vector<vf::MtpLane> lanes;
                    for (int lane = 0; lane < lanes_max; ++lane) {
                        lanes.push_back({static_cast<vf::Session*>(set[lane]), tok[lane], draft[lane], pos[lane]});
                    }
                    ok(vf_flash_verify_mtp2_batch(lanes.data(), lanes_max, out.data(), 0, nullptr, error_buffer,
                                                  sizeof(error_buffer)), "batch verify");
                } else {
                    for (int lane = 0; lane < lanes_max; ++lane) {
                        ok(vf_text_verify_mtp2(set[lane], tok[lane], draft[lane], pos[lane], 2, &out[lane], nullptr,
                                               vocab, 0, nullptr, error_buffer, sizeof(error_buffer)), "single verify");
                    }
                }
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                if (rep >= 2) {
                    total += ms;
                }
                for (int lane = 0; lane < lanes_max; ++lane) {
                    tok[lane] = out[lane].tokens[out[lane].count - 1];
                    pos[lane] += out[lane].count;
                    draft[lane] = out[lane].draft;
                    committed += rep >= 2 ? out[lane].count : 0;
                }
            }
            std::printf("   %s: %.3f ms per 4-lane step, %.2f tokens/step\n",
                        mode ? "batched W=4 verify" : "4 x one-lane verify", total / (reps - 2),
                        double(committed) / (reps - 2));
        }
        for (auto* x : ta) vf_text_session_free(x);
        for (auto* x : tb) vf_text_session_free(x);
    }
    // Trunk state: one plain decode per lane from each copy must give identical logits.
    for (int lane = 0; lane < lanes_max; ++lane) {
        const int at = index[lane];
        const uint32_t a = decode(single[lane], greedy[lane][at], P[lane] + at, logits);
        const uint32_t b = decode(batch[lane], greedy[lane][at], P[lane] + at, other);
        CHECK(a == b && a == greedy[lane][at + 1] && std::memcmp(logits.data(), other.data(), 4 * vocab) == 0,
              "lane %d post-batch plain decode differs (token %u vs %u)", lane, a, b);
    }
    uint64_t widths[5];
    vf_flash_mtp_batch_counts(widths);
    std::printf("   verify: %d accepted, %d rejected rows; batch steps by width 1..4: %llu %llu %llu %llu\n",
                accepted, rejected, (unsigned long long)widths[1], (unsigned long long)widths[2],
                (unsigned long long)widths[3], (unsigned long long)widths[4]);
    uint64_t fused[15];
    vf_flash_batch_counts(fused);
    std::printf("   fused MoE layers W1/W2/W3/W4: %llu/%llu/%llu/%llu\n",
                (unsigned long long)fused[11], (unsigned long long)fused[12],
                (unsigned long long)fused[13], (unsigned long long)fused[14]);
    const auto& rx = vf::row_exact_qmv::calls;
    std::printf("   routes at 6/8 rows: row-exact %llu/%llu, HC-v2 %llu/%llu, router softmax %llu/%llu, "
                "router GEMV %llu/%llu\n",
                (unsigned long long)rx[6], (unsigned long long)rx[8],
                (unsigned long long)vf::flash_hc_v2::calls_by_width[6],
                (unsigned long long)vf::flash_hc_v2::calls_by_width[8],
                (unsigned long long)vf::flash_decode_moe::router_softmax_calls[6],
                (unsigned long long)vf::flash_decode_moe::router_softmax_calls[8],
                (unsigned long long)vf::flash_decode_moe::router_gemv_calls[6],
                (unsigned long long)vf::flash_decode_moe::router_gemv_calls[8]);
    CHECK(rx[8] > 0 && vf::flash_hc_v2::calls_by_width[8] > 0 &&
          vf::flash_decode_moe::router_softmax_calls[8] > 0, "an eight-row fused route was not taken");
    const auto& pl = vf::flash_mtp::pair_lane_layers;
    std::printf("   batched verify-pair QSA layers W2/W3/W4: %llu/%llu/%llu (selector W2/W3/W4: %llu/%llu/%llu, "
                "attention W4: %llu)\n",
                (unsigned long long)pl[2], (unsigned long long)pl[3], (unsigned long long)pl[4],
                (unsigned long long)vf::flash_batch_qsa::select_calls[2],
                (unsigned long long)vf::flash_batch_qsa::select_calls[3],
                (unsigned long long)vf::flash_batch_qsa::select_calls[4],
                (unsigned long long)vf::flash_batch_qsa::attention_calls[4]);
    bool any_qsa = false;
    for (int i = 0; i < trunk_layers; ++i) any_qsa |= is_qsa(i);
    if (any_qsa && prompt_len > 2200 && vf::flash_batch_qsa::enabled()) {
        CHECK(pl[4] > 0 && pl[2] > 0, "the batched verify-pair QSA route was not taken");
    }
    for (auto* s : single) vf_text_session_free(s);
    for (auto* s : batch) vf_text_session_free(s);
    vf_text_model_free(handle);
    return 0;
}

void check_spec_state(const vf::Session& a, const vf::Session& b);

int run_mtp_nonfinite(const Geo& g, int ctx, bool observed = false) {
    mx::set_cache_limit(size_t{512} << 20);
    auto* handle = make_model(g, true);
    auto& model = *static_cast<vf::Model*>(handle);
    constexpr uint32_t poisoned = 248111;
    std::vector<float> logits(vf::vocabulary), expected_logits(vf::vocabulary);
    const auto scales_name = std::string(vf::embedding_name) + ".scales";
    const auto original_scales = model.weights.get(scales_name);
    auto bad_scales = mx::full({1, original_scales.shape(1)}, std::numeric_limits<float>::quiet_NaN(),
                               original_scales.dtype());
    auto poison = mx::slice_update(original_scales, bad_scales, {poisoned, 0},
                                   {poisoned + 1, original_scales.shape(1)});
    mx::eval(poison);

    for (const int width : {1, 4}) {
        const int bad_lane = width == 1 ? 0 : 1;
        const auto plan = observed && width > 1 && mx::metal::is_nax_available()
            ? vf::precision::c_verify_nax_qmv : vf::precision::exact;
        if (plan) {
            CHECK(vf_text_model_has_nax_verify(handle), "candidate has no eligible Flash projections");
        }
        constexpr auto max_rows = vf::flash_mtp::max_verify_rows;
        std::array<float, 4 * max_rows> expected_probabilities{}, probabilities{};
        std::array<vf::MtpLane, 4> lanes{};
        std::array<vf::Session*, 4> reference{};
        std::array<vf::MtpStep, 4> expected{}, actual{};
        for (int n = 0; n < width; ++n) {
            const auto ids = prompt(ctx - n, 70 + n);
            auto seed = [&](vf::Session*& output) {
                void* raw = nullptr;
                ok(vf_text_session_new_bounded(handle, ctx + 16, &raw, error_buffer,
                                               sizeof(error_buffer)), "session");
                output = static_cast<vf::Session*>(raw);
                ok(vf_text_mtp_enable(raw, error_buffer, sizeof(error_buffer)), "mtp enable");
                const auto token = prefill(raw, ids, logits);
                uint32_t proposal = 0;
                ok(vf_text_mtp_draft(raw, token, &proposal, error_buffer, sizeof(error_buffer)), "draft");
                return std::pair{token, proposal};
            };
            auto [token, proposal] = seed(lanes[n].session);
            CHECK(seed(reference[n]) == (std::pair{token, proposal}), "different reference seed");
            CHECK(token != poisoned && proposal != poisoned, "poison overlaps a healthy token");
            lanes[n].tok0 = token;
            lanes[n].draft1 = n == bad_lane ? poisoned : proposal;
            lanes[n].position = static_cast<int32_t>(ids.size());
        }

        for (int n = 0; n < width; ++n) {
            const auto& lane = lanes[n];
            if (n != bad_lane) {
                auto* output = observed ? expected_probabilities.data() + n * max_rows : nullptr;
                if (observed) {
                    std::vector<float> conflicting_logits(2 * logits.size());
                    CHECK(vf_text_verify_mtp2(reference[n], lane.tok0, lane.draft1, lane.position, 2, &expected[n],
                                             conflicting_logits.data(), logits.size(), plan, output,
                                             error_buffer, sizeof(error_buffer)) != 0 &&
                          std::strstr(error_buffer, "cannot combine logits and probabilities"),
                          "combined MTP readouts should fail before verification");
                }
                ok(vf_text_verify_mtp2(reference[n], lane.tok0, lane.draft1, lane.position, 2, &expected[n],
                                       nullptr, logits.size(), plan, output, error_buffer, sizeof(error_buffer)), "reference");
            }
        }
        model.weights.tensors.insert_or_assign(scales_name, poison);
        const auto nax_before = vf::nax_verify_qmv::calls[2 * width];
        auto* output = observed ? probabilities.data() : nullptr;
        if (observed && width == 1) {
            const auto& lane = lanes.front();
            ok(vf_text_verify_mtp2(lane.session, lane.tok0, lane.draft1, lane.position, 2, actual.data(),
                                   nullptr, logits.size(), plan, output, error_buffer, sizeof(error_buffer)),
               "observe single non-finite lane");
        } else {
            ok(vf_flash_verify_mtp2_batch(lanes.data(), width, actual.data(), plan, output, error_buffer,
                                          sizeof(error_buffer)), "verify with non-finite lane");
        }
        if (plan) {
            CHECK(vf::nax_verify_qmv::calls[2 * width] > nax_before, "observed Flash MTP did not use NAX");
        }
        model.weights.tensors.insert_or_assign(scales_name, original_scales);
        CHECK(actual[bad_lane].count == 0 && actual[bad_lane].draft == UINT32_MAX,
              "non-finite lane must report zero tokens and no draft");
        CHECK(!vf_text_mtp_ready(lanes[bad_lane].session), "non-finite lane must leave its MTP timeline");
        for (int n = 0; n < width; ++n) {
            const auto& lane = lanes[n];
            if (n != bad_lane) {
                CHECK(std::memcmp(&actual[n], &expected[n], sizeof(vf::MtpStep)) == 0,
                      "W=%d, healthy lane %d differs", width, n);
                CHECK(vf_text_mtp_ready(lane.session), "healthy lane lost its MTP timeline");
                if (observed) {
                    for (size_t row = 0; row < actual[n].count; ++row) {
                        const auto p = probabilities[n * max_rows + row];
                        CHECK(p > 0.0f && p <= 1.0f, "invalid probability for healthy lane %d row %zu", n, row);
                        CHECK(std::bit_cast<uint32_t>(p) == std::bit_cast<uint32_t>(expected_probabilities[n * max_rows + row]),
                              "probability bits differ for healthy lane %d row %zu", n, row);
                    }
                    check_spec_state(*lane.session, *reference[n]);
                }
            }
            const auto count = expected[n].count;
            const auto input = count ? expected[n].tokens[count - 1] : lane.tok0;
            const auto next_position = lane.position + static_cast<int32_t>(count);
            const auto token = decode(lane.session, input, next_position, logits);
            const auto reference_token = decode(reference[n], input, next_position, expected_logits);
            CHECK(token == reference_token &&
                  std::memcmp(logits.data(), expected_logits.data(), logits.size() * sizeof(float)) == 0,
                  "W=%d, lane %d resumed with different logits", width, n);
            vf_text_session_free(lane.session);
            vf_text_session_free(reference[n]);
        }
    }
    vf_text_model_free(handle);
    return 0;
}

auto mtp_stats(const vf::flash_mtp::Stats& stats) {
    return std::array{stats.accepted, stats.drafts, stats.draft_rows, stats.verify_steps,
                      stats.committed, stats.folded_rows};
}

void check_array(const std::optional<Array>& a, const std::optional<Array>& b, const char* name) {
    CHECK(a.has_value() == b.has_value() && (!a || mismatches(*a, *b) == 0), "%s differs", name);
}

void check_attention(const vf::AttentionCache& a, const vf::AttentionCache& b) {
    CHECK(a.kv_length == b.kv_length && a.max_capacity == b.max_capacity, "K/V bounds differ");
    const auto visible_kv = [](const vf::AttentionCache& c) -> std::optional<std::pair<Array, Array>> {
        if (c.kv_length <= 0) return std::nullopt;
        if (c.paged) {
            auto idx = mx::reshape(mx::arange(c.kv_length, mx::int32), {1, c.kv_length});
            auto mapped = mx::squeeze(c.paged->remap(idx, c.kv_length, {}), 0);
            return std::pair<Array, Array>{mx::take(c.paged->keys, mapped, 1),
                                           mx::take(c.paged->values, mapped, 1)};
        }
        if (c.keys && c.values) {
            const auto prefix = [](const Array& x, int length) {
                return mx::slice(x, {0, 0, 0}, {x.shape(0), length, x.shape(2)});
            };
            return std::pair<Array, Array>{prefix(*c.keys, c.kv_length), prefix(*c.values, c.kv_length)};
        }
        return std::nullopt;
    };
    const bool a_has_kv = a.keys.has_value() || a.paged != nullptr;
    const bool b_has_kv = b.keys.has_value() || b.paged != nullptr;
    CHECK(a_has_kv == b_has_kv, "K/V presence differs");
    if (a.kv_length && a.kv_length == b.kv_length && a_has_kv && b_has_kv) {
        auto akv = visible_kv(a);
        auto bkv = visible_kv(b);
        CHECK(akv.has_value() && bkv.has_value(), "visible K/V unavailable");
        if (akv && bkv) {
            CHECK(mismatches(akv->first, bkv->first) == 0, "keys differ");
            CHECK(mismatches(akv->second, bkv->second) == 0, "values differ");
        }
    }
    check_array(a.conv_tail, b.conv_tail, "attention convolution tail");
    check_array(a.recurrent, b.recurrent, "recurrent state");
    check_array(a.index_tail, b.index_tail, "index tail");
    check_array(a.index_tail_positions, b.index_tail_positions, "index tail positions");
    CHECK(a.index_keys.has_value() == b.index_keys.has_value(), "index bank presence differs");
    if (a.index_keys && b.index_keys) {
        const auto bank = vf::attention_detail::index_prefix(a);
        CHECK(mismatches(bank, vf::attention_detail::index_prefix(b)) == 0, "index bank differs");
    }
    // The mirror can retain inactive storage after rollback. Each active FP32 row matches its bank.
    for (const auto* cache : {&a, &b}) {
        const int active = std::min(cache->index_f32_rows, vf::transaction::index_rows(*cache));
        if (active > 0) {
            const auto prefix = [active](const Array& x) {
                return mx::slice(x, {0, 0}, {active, x.shape(1)});
            };
            CHECK(mismatches(prefix(*cache->index_keys_f32),
                             mx::astype(prefix(*cache->index_keys), mx::float32)) == 0,
                  "active FP32 index mirror differs from the bank");
        }
    }
    CHECK(a.qk_scales.has_value() == b.qk_scales.has_value(), "Q/K scale presence differs");
    if (a.qk_scales && b.qk_scales) {
        for (size_t n = 0; n < a.qk_scales->size(); ++n) {
            check_array((*a.qk_scales)[n], (*b.qk_scales)[n], "Q/K scales");
        }
    }
}

void check_spec_state(const vf::Session& a, const vf::Session& b) {
    CHECK(a.savepoints.depth() == b.savepoints.depth() && a.fold_suppressed == b.fold_suppressed,
          "trunk transaction state differs");
    for (size_t i = 0; i < a.layers.size(); ++i) {
        check_attention(a.layers[i].attention, b.layers[i].attention);
        const auto& pa = a.layers[i].ple;
        const auto& pb = b.layers[i].ple;
        CHECK(pa.token_history == pb.token_history && pa.hash_tables.has_value() == pb.hash_tables.has_value(),
              "PLE history or hash table presence differs");
        check_array(pa.conv_tail, pb.conv_tail, "PLE convolution tail");
    }
    const auto& ha = *a.flash_mtp;
    const auto& hb = *b.flash_mtp;
    CHECK(ha.pending_position == hb.pending_position && ha.consumed == hb.consumed && ha.valid == hb.valid,
          "head timeline differs");
    CHECK(mtp_stats(ha.stats) == mtp_stats(hb.stats), "head counters differ");
    CHECK(ha.copy.length() == hb.copy.length(), "copy history length differs");
    check_array(ha.pending, hb.pending, "pending head row");
    check_attention(ha.attention, hb.attention);
}

void check_streamed_draft_head(const Geo& g) {
    namespace packing = vf::dsv41::packed_head;
    const std::string key(vf::head_name);
    const int vocab = vf::vocabulary;
    const size_t bytes = size_t(vocab) * g.hidden * sizeof(uint16_t);
    const std::unique_ptr<FILE, decltype(&std::fclose)> file(std::tmpfile(), std::fclose);
    if (!file) throw std::runtime_error("could not create vocabulary head fixture");
    const int fd = fileno(file.get());
    {
        std::vector<uint16_t> tile(size_t(packing::kPackTileRows) * g.hidden);
        for (int row = 0; row < vocab; row += packing::kPackTileRows) {
            const size_t count = size_t(std::min(packing::kPackTileRows, vocab - row)) * g.hidden;
            for (size_t i = 0; i < count; ++i) {
                const uint32_t seed = uint32_t(i + size_t(row) * g.hidden) * 2654435761u;
                tile[i] = uint16_t(0x3c00 + ((seed >> 20) & 0x1ff)) | ((seed >> 16) & 0x8000);
            }
            if (std::fwrite(tile.data(), sizeof(uint16_t), count, file.get()) != count) {
                throw std::runtime_error("could not write vocabulary head fixture");
            }
        }
        if (std::fflush(file.get()) != 0) throw std::runtime_error("could not flush vocabulary head fixture");
    }

    struct Trace {
        uint64_t bytes;
        uint32_t seed;
        uint32_t proposed;
        vf::MtpStep step{};
        std::vector<float> logits;
    };
    const auto run = [&](bool streamed) {
        void* handle = nullptr;
        const uint8_t layer = 1;
        ok(vf_text_model_new(&layer, 1, eos_token, g.top_k, true, 64, 8, 0, false, false, &handle,
                             error_buffer, sizeof(error_buffer)), "model");
        const std::unique_ptr<void, decltype(&vf_text_model_free)> owner(handle, vf_text_model_free);
        auto& model = *static_cast<vf::Model*>(handle);
        build_flash_model(model, g, 1, "G", -1);
        for (const auto* part : {".weight", ".scales", ".biases"}) {
            model.weights.tensors.erase(key + part);
        }
        model.weights.overrides.erase(key);
        ok(vf_text_mtp_request(handle, error_buffer, sizeof(error_buffer)), "request MTP");
        vf_flash_mtp_draft_head_policy(handle, true);
        if (streamed) {
            bool packed = false;
            ok(vf_text_load_packed_head(handle, key.c_str(), fd, 0, vocab, g.hidden, "vocab fixture",
                                       &packed, error_buffer, sizeof(error_buffer)), "load packed head");
            if (!packed) throw std::runtime_error("fixture did not pack from descriptor");
        } else {
            Array dense_head(mx::allocator::malloc(bytes), {vocab, g.hidden}, mx::bfloat16);
            vf::PinnedFdReader reader(fd, "vocab fixture");
            reader.read(reinterpret_cast<char*>(dense_head.data<uint16_t>()), bytes, 0);
            model.weights.tensors.emplace(key + ".weight", std::move(dense_head));
        }
        ok(vf_text_model_check(handle, error_buffer, sizeof(error_buffer)), "check MTP model");
        if (!model.flash_mtp || !model.flash_mtp->draft_head ||
            model.flash_mtp->draft_head->bits != 3 || !model.weights.packed_projection(key)) {
            throw std::runtime_error("model check did not install the packed head and Q3 draft");
        }

        void* session = nullptr;
        ok(vf_text_session_new_bounded(handle, 64, &session, error_buffer, sizeof(error_buffer)), "session");
        std::unique_ptr<void, decltype(&vf_text_session_free)> lane(session, vf_text_session_free);
        ok(vf_text_mtp_enable(session, error_buffer, sizeof(error_buffer)), "enable MTP");
        const auto ids = prompt(15, 111);
        Trace trace{vf_text_model_weight_bytes(handle), 0, 0, {}, std::vector<float>(2 * vocab)};
        std::vector<float> prefill_logits(vocab);
        trace.seed = prefill(session, ids, prefill_logits);
        ok(vf_text_mtp_draft(session, trace.seed, &trace.proposed, error_buffer, sizeof(error_buffer)), "draft");
        ok(vf_text_verify_mtp2(session, trace.seed, trace.proposed, ids.size(), 2, &trace.step,
                               trace.logits.data(), vocab, vf::precision::exact, nullptr,
                               error_buffer, sizeof(error_buffer)), "verify");
        trace.logits.insert(trace.logits.end(), prefill_logits.begin(), prefill_logits.end());
        if (streamed) {
            lane.reset();
            setenv("VESPERFORGE_MTP_DRAFT_HEAD_BITS", "4", 1);
            ok(vf_text_model_check(handle, error_buffer, sizeof(error_buffer)), "recheck with Q4 draft");
            CHECK(model.flash_mtp->draft_head && model.flash_mtp->draft_head->bits == 4,
                  "recheck must use the new draft bit width");
            unsetenv("VESPERFORGE_MTP_DRAFT_HEAD_BITS");
            vf_flash_mtp_draft_head_policy(handle, false);
            ok(vf_text_model_check(handle, error_buffer, sizeof(error_buffer)), "recheck without Q3 draft");
            CHECK(model.flash_mtp && !model.flash_mtp->draft_head && model.weights.packed_projection(key),
                  "recheck must drop the draft and keep packed vocabulary weights");
        }
        return trace;
    };
    setenv("VESPERFORGE_MTP_DRAFT_HEAD_BITS", "3", 1);
    const auto reference = run(false);
    const auto streamed = run(true);
    unsetenv("VESPERFORGE_MTP_DRAFT_HEAD_BITS");
    CHECK(streamed.bytes == reference.bytes && streamed.seed == reference.seed &&
          streamed.proposed == reference.proposed, "streamed MTP changed resident bytes or draft");
    CHECK(streamed.step.count == reference.step.count && streamed.step.draft == reference.step.draft &&
          std::equal(streamed.step.tokens, streamed.step.tokens + streamed.step.count, reference.step.tokens),
          "streamed MTP changed verified tokens");
    CHECK(std::memcmp(streamed.logits.data(), reference.logits.data(),
                      reference.logits.size() * sizeof(float)) == 0,
          "streamed MTP changed prefill or verify logits");
    std::printf("streamed Flash MTP head, %llu resident bytes\n", static_cast<unsigned long long>(streamed.bytes));
}

int run_spec_draft(const Geo& g) {
    mx::set_cache_limit(size_t{512} << 20);
    auto* handle = make_model(g, true);
    auto& model = *static_cast<vf::Model*>(handle);
    auto& w = model.weights;
    constexpr int block = vf::attention_detail::block_size;
    static_assert(block == 4);
    constexpr int ctx = 4 * block - 1;
    const auto ids = prompt(ctx, 114);
    std::vector<float> logits(vf::vocabulary);
    auto seed = [&](bool mtp, uint32_t& token) {
        void* raw = nullptr;
        ok(vf_text_session_new_bounded(handle, ctx + 48, &raw, error_buffer, sizeof(error_buffer)), "session");
        if (mtp) {
            ok(vf_text_mtp_enable(raw, error_buffer, sizeof(error_buffer)), "mtp enable");
        }
        token = prefill(raw, ids, logits);
        if (mtp) {
            uint32_t proposal = 0;
            ok(vf_text_mtp_draft(raw, token, &proposal, error_buffer, sizeof(error_buffer)), "draft");
        }
        return static_cast<vf::Session*>(raw);
    };

    const auto* previous = std::getenv("VESPERFORGE_MTP_SPEC_DRAFT");
    const std::optional<std::string> spec_setting = previous ? std::make_optional(std::string(previous)) : std::nullopt;
    constexpr const char* head_hot = "mtp.fc_embedding.fast";
    affine(w, head_hot, {g.hidden, g.hidden}, 64, 6, 172, 0.2f);
    const std::string trunk_hot = std::string(vf::head_name) + ".fast";
    for (const auto* suffix : {".weight", ".scales", ".biases"}) {
        w.tensors.insert_or_assign(trunk_hot + suffix, w.get(std::string(vf::head_name) + suffix));
    }
    w.has_fast_hot_weights = true;

    uint32_t first = 0, ref_seed = 0, spec_seed = 0;
    auto* plain = seed(false, first);
    auto* control = seed(true, ref_seed);
    auto* spec = seed(true, spec_seed);
    CHECK(first == ref_seed && first == spec_seed, "different verification seeds");
    std::vector<uint32_t> greedy{first};
    for (int p = ctx; p < ctx + 32; ++p) {
        greedy.push_back(decode(plain, greedy.back(), p, logits));
    }
    vf_text_session_free(plain);

    enum Case { accept, reject, draft_stop, first_stop, second_stop, host_logits, hot };
    constexpr Case cases[] = {accept, accept, reject, reject, reject, reject, accept, reject,
                              draft_stop, first_stop, second_stop, host_logits, hot};
    const auto checked = vf::flash_mtp::checked_steps;
    int at = 0;
    int crossed = 0;
    for (const auto test : cases) {
        const uint32_t tok0 = greedy[at], top0 = greedy[at + 1], top1 = greedy[at + 2];
        const uint32_t wrong = (top0 + 7) % 248000;
        const uint32_t draft1 = test == reject ? wrong : test == draft_stop ? eos_token : top0;
        std::vector<uint32_t> stops;
        CHECK(test != draft_stop || top0 != eos_token, "draft stop overlaps the first verified token");
        CHECK(test != second_stop || top0 != top1, "second stop overlaps the first verified token");
        if (test == draft_stop || test == first_stop || test == second_stop) {
            stops = {test == draft_stop ? draft1 : test == first_stop ? top0 : top1};
        }
        control->stop_ids = spec->stop_ids = stops;
        std::vector<float> ref_logits, got_logits;
        if (test == host_logits) {
            ref_logits.resize(2 * vf::vocabulary);
            got_logits.resize(2 * vf::vocabulary);
        }
        vf::MtpStep expect{}, got{};
        const auto totals = vf::flash_mtp::totals;
        const auto call = [&](vf::Session& session, vf::MtpStep& step, std::span<float> output) {
            if (test == hot) {
                vf::verify_flash_mtp2(session, tok0, draft1, ctx + at, step, output);
                return;
            }
            vf::precision::Scope scope(vf::call_context(&model, vf::precision::exact, vf::precision::Phase::decode, nullptr, 0));
            vf::verify_flash_mtp2(session, tok0, draft1, ctx + at, step, output);
        };
        if (test == hot) {
            vf::DecodeHotWeightsScope overlay(w, true, 2, true);
            CHECK(w.has_fast(vf::head_name) && w.has_fast("mtp.fc_embedding"), "hot weights are unavailable");
        }
        const auto hot_calls = vf::fast_hot_weight_calls;
        setenv("VESPERFORGE_MTP_SPEC_DRAFT", "0", 1);
        call(*control, expect, ref_logits);
        const auto control_hot_calls = vf::fast_hot_weight_calls;
        const auto expect_totals = mtp_stats(vf::flash_mtp::totals);
        vf::flash_mtp::totals = totals;
        setenv("VESPERFORGE_MTP_SPEC_DRAFT", "1", 1);
        if (test == reject || test == second_stop) {
            const vf::MtpLane lane{spec, tok0, draft1, ctx + at};
            ok(vf_flash_verify_mtp2_batch(&lane, 1, &got, 0, nullptr, error_buffer, sizeof(error_buffer)), "single batch lane");
        } else {
            call(*spec, got, got_logits);
        }
        if (test == hot) {
            const auto expected_calls = vf::flash_mtp_check() ? 3u : 1u;
            CHECK(control_hot_calls - hot_calls == expected_calls &&
                  vf::fast_hot_weight_calls - control_hot_calls == expected_calls,
                  "the trunk and head used the wrong weights");
        }
        CHECK(std::memcmp(&expect, &got, sizeof(expect)) == 0, "verification result differs in case %d", test);
        CHECK(mtp_stats(vf::flash_mtp::totals) == expect_totals, "total counters differ in case %d", test);
        CHECK(ref_logits.empty() || std::memcmp(ref_logits.data(), got_logits.data(), ref_logits.size() * sizeof(float)) == 0,
              "host logits differ");
        const auto count = draft1 == top0 && !control->stops(top0) ? 2u : 1u;
        CHECK(got.count == count && got.tokens[0] == top0 && got.tokens[count - 1] == greedy[at + count],
              "wrong committed tokens in case %d", test);
        CHECK(expect_totals[1] == totals.drafts + 1 && expect_totals[2] == totals.draft_rows + 1 &&
              expect_totals[3] == totals.verify_steps + 1, "wrong draft or verification counts");
        check_spec_state(*control, *spec);
        crossed += (ctx + at) / block != (ctx + at + count) / block;
        at += count;
    }
    CHECK(crossed > 0, "the verification pairs did not cross a QSA block boundary");
    CHECK(!vf::flash_mtp_check() || vf::flash_mtp::checked_steps == checked + 2 * std::size(cases),
          "the plain replay did not check both paths");

    // Poison each verification row in turn and compare both modes to the same intact frontier.
    constexpr uint32_t poisoned = 248111;
    const auto scales_name = std::string(vf::embedding_name) + ".scales";
    const auto original_scales = w.get(scales_name);
    auto poison = mx::slice_update(
        original_scales,
        mx::full({1, original_scales.shape(1)}, std::numeric_limits<float>::quiet_NaN(), original_scales.dtype()),
        {poisoned, 0}, {poisoned + 1, original_scales.shape(1)});
    mx::eval(poison);
    control->stop_ids.clear();
    spec->stop_ids.clear();
    w.tensors.insert_or_assign(scales_name, poison);
    const auto intact = mtp_stats(vf::flash_mtp::totals);
    for (auto* session : {control, spec}) {
        setenv("VESPERFORGE_MTP_SPEC_DRAFT", session == spec ? "1" : "0", 1);
        for (const bool first_row : {true, false}) {
            vf::MtpStep step{};
            bool nonfinite = false;
            try {
                vf::verify_flash_mtp2(*session, first_row ? poisoned : greedy[at],
                                     first_row ? greedy[at + 1] : poisoned, ctx + at, step, {});
            } catch (const vf::NonFiniteMtpLogits&) {
                nonfinite = true;
            }
            CHECK(nonfinite && step.count == 0, "non-finite row committed");
            CHECK(mtp_stats(vf::flash_mtp::totals) == intact, "non-finite row changed totals");
            check_spec_state(*control, *spec);
        }
    }
    w.tensors.insert_or_assign(scales_name, original_scales);
    if (spec_setting) {
        setenv("VESPERFORGE_MTP_SPEC_DRAFT", spec_setting->c_str(), 1);
    } else {
        unsetenv("VESPERFORGE_MTP_SPEC_DRAFT");
    }
    vf_text_session_free(spec);
    vf_text_session_free(control);
    vf_text_model_free(handle);
    std::printf("   %zu spec-draft steps and four non-finite retries compared at 0 ULP\n", std::size(cases));
    return 0;
}

int run_wide_spec(const Geo& g) {
    mx::set_cache_limit(size_t{512} << 20);
    auto* handle = make_model(g, true);
    auto& model = *static_cast<vf::Model*>(handle);
    auto& weights = model.weights;
    constexpr int ctx = 255;  // The first four-row step crosses a pool and grows K/V.
    const auto inputs = prompt(ctx, 211);
    std::vector<float> logits(vf::vocabulary);
    const auto seed = [&](bool mtp, uint32_t& token) {
        void* raw = nullptr;
        ok(vf_text_session_new_bounded(handle, ctx + 4096, &raw, error_buffer, sizeof(error_buffer)), "session");
        if (mtp) {
            ok(vf_text_mtp_enable(raw, error_buffer, sizeof(error_buffer)), "mtp enable");
        }
        token = prefill(raw, inputs, logits);
        if (mtp) {
            uint32_t proposal = 0;
            ok(vf_text_mtp_draft(raw, token, &proposal, error_buffer, sizeof(error_buffer)), "draft");
        }
        return static_cast<vf::Session*>(raw);
    };

    uint32_t first = 0, stock_first = 0, spec_first = 0;
    auto* plain = seed(false, first);
    auto* stock = seed(true, stock_first);
    auto* spec = seed(true, spec_first);
    CHECK(first == stock_first && first == spec_first, "different verification seeds");
    std::vector<uint32_t> greedy{first};
    for (int i = 0; i < 128; ++i) {
        greedy.push_back(decode(plain, greedy.back(), ctx + i, logits));
    }
    vf_text_session_free(plain);

    for (uint32_t max_rows : {0u, 1u}) {
        vf::MtpStep step{};
        CHECK(vf_text_verify_mtp2(spec, first, greedy[1], ctx, max_rows, &step, nullptr, vf::vocabulary, 0, nullptr,
                                  error_buffer, sizeof(error_buffer)) != 0 && step.count == 0,
              "native verification accepted a %u-row limit", max_rows);
        check_spec_state(*stock, *spec);
    }
    {
        uint32_t peer_first = 0;
        auto* peer = seed(true, peer_first);
        CHECK(peer_first == first, "peer seed differed");
        for (uint32_t bad_cap : {0u, 1u}) {
            const vf::MtpLane mixed[2]{
                {spec, first, greedy[1], ctx, 2},
                {peer, peer_first, greedy[1], ctx, bad_cap},
            };
            vf::MtpStep steps[2]{};
            CHECK(vf_flash_verify_mtp2_batch(mixed, 2, steps, 0, nullptr, error_buffer, sizeof(error_buffer)) != 0 &&
                  steps[0].count == 0 && steps[1].count == 0,
                  "Flash MTP batch accepted a mixed lane with max_rows=%u", bad_cap);
            check_spec_state(*stock, *spec);
            check_spec_state(*stock, *peer);
        }
        vf_text_session_free(peer);
    }

    const auto checked = vf::flash_mtp::checked_steps;
    int at = 0, cases = 0;
    const auto verify = [&](vf::Session& session, std::span<const uint32_t> ids, bool predict, vf::MtpStep& result,
                            std::span<float> out = {}) {
        setenv("VESPERFORGE_MTP_SPEC_WIDE", predict ? "1" : "0", 1);
        vf::precision::Scope scope(vf::call_context(&model, vf::precision::exact, vf::precision::Phase::decode,
                                                    nullptr, 0));
        vf::verify_flash_mtp_rows(session, ids, ctx + at, result, out);
    };
    setenv("VESPERFORGE_MTP_SPEC_DRAFT", "1", 1);
    const auto layer = std::find_if(model.layers.begin(), model.layers.end(), [](const auto& l) { return !l.linear; });
    CHECK(layer != model.layers.end(), "test model needs a QSA layer");
    const size_t qsa = static_cast<size_t>(layer - model.layers.begin());
    const int initial_capacity = spec->layers[qsa].attention.keys->shape(1);

    // Each input row after row zero can be the first rejected row.
    for (const int width : {4, 6, 8}) {
        for (int reject = 0; reject < width; ++reject) {
            std::vector<uint32_t> ids(greedy.begin() + at, greedy.begin() + at + width);
            if (reject > 0) {
                ids[reject] = (ids[reject] + 7) % 248000;
            }
            vf::MtpStep reference{}, actual{};
            const auto totals = vf::flash_mtp::totals;
            const auto dense_before = vf::qsa_native::counts.dense_rows;
            verify(*stock, ids, false, reference);
            const auto dense_stock = vf::qsa_native::counts.dense_rows;
            const auto reference_totals = mtp_stats(vf::flash_mtp::totals);
            vf::flash_mtp::totals = totals;
            verify(*spec, ids, true, actual);
            const auto dense_spec = vf::qsa_native::counts.dense_rows;
            CHECK(dense_spec - dense_stock == dense_stock - dense_before + (reject > 0),
                  "%d rows with rejection at %d did not run the predicted head", width, reject);
            CHECK(std::memcmp(&reference, &actual, sizeof(actual)) == 0 &&
                  actual.count == static_cast<uint32_t>(reject == 0 ? width : reject),
                  "%d rows with rejection at %d differ", width, reject);
            CHECK(mtp_stats(vf::flash_mtp::totals) == reference_totals, "wide step changed total counters");
            check_spec_state(*stock, *spec);
            at += actual.count;
            ++cases;
        }

        std::vector<uint32_t> ids(greedy.begin() + at, greedy.begin() + at + width);
        // Stop at the first occurrence of the last input token, including when it repeats.
        const auto stop = std::find(ids.begin() + 1, ids.end(), ids.back()) - ids.begin();
        stock->stop_ids = spec->stop_ids = {ids.back()};
        vf::MtpStep reference{}, actual{};
        verify(*stock, ids, false, reference);
        verify(*spec, ids, true, actual);
        CHECK(std::memcmp(&reference, &actual, sizeof(actual)) == 0 && actual.count == stop,
              "%d rows stopped at a different position", width);
        check_spec_state(*stock, *spec);
        at += actual.count;
        ++cases;
        stock->stop_ids.clear();
        spec->stop_ids.clear();
    }
    CHECK(spec->layers[qsa].attention.keys->shape(1) > initial_capacity, "the test did not grow the K/V allocation");
    CHECK(!vf::flash_mtp_check() || vf::flash_mtp::checked_steps == checked + 2 * cases,
          "the plain replay did not check both wide paths");

    // A poison at any input row leaves all state at the previous committed frontier.
    constexpr uint32_t poisoned = 248111;
    const auto scales_name = std::string(vf::embedding_name) + ".scales";
    const auto scales = weights.get(scales_name);
    auto poison = mx::slice_update(scales, mx::full({1, scales.shape(1)},
        std::numeric_limits<float>::quiet_NaN(), scales.dtype()), {poisoned, 0}, {poisoned + 1, scales.shape(1)});
    mx::eval(poison);
    weights.tensors.insert_or_assign(scales_name, poison);
    int retries = 0;
    for (const int width : {4, 6, 8}) {
        for (int row = 0; row < width; ++row) {
            std::vector<uint32_t> ids(greedy.begin() + at, greedy.begin() + at + width);
            ids[row] = poisoned;
            const auto totals = mtp_stats(vf::flash_mtp::totals);
            const auto history = spec->flash_mtp->copy.length();
            vf::MtpStep result{};
            bool rejected = false;
            try {
                verify(*spec, ids, true, result);
            } catch (const vf::NonFiniteMtpLogits&) {
                rejected = true;
            }
            CHECK(rejected && result.count == 0 && spec->flash_mtp->copy.length() == history &&
                  mtp_stats(vf::flash_mtp::totals) == totals, "%d rows poisoned at %d committed", width, row);
            check_spec_state(*stock, *spec);
            ++retries;
        }
    }
    weights.tensors.insert_or_assign(scales_name, scales);

    // Compare logits at the recovered frontier, as well as the following draft and state.
    std::vector<float> expected(8 * vf::vocabulary), recovered(expected.size());
    const std::span<const uint32_t> rows(greedy.data() + at, 8);
    vf::MtpStep reference{}, actual{};
    verify(*stock, rows, false, reference, expected);
    verify(*spec, rows, true, actual, recovered);
    CHECK(std::memcmp(expected.data(), recovered.data(), expected.size() * sizeof(float)) == 0 &&
          std::memcmp(&reference, &actual, sizeof(actual)) == 0, "logits or next draft differ after retry");
    check_spec_state(*stock, *spec);

    unsetenv("VESPERFORGE_MTP_SPEC_DRAFT");
    unsetenv("VESPERFORGE_MTP_SPEC_WIDE");
    vf_text_session_free(spec);
    vf_text_session_free(stock);
    vf_text_model_free(handle);
    std::printf("   %d wide steps and %d non-finite retries compared at 0 ULP\n", cases, retries);
    return 0;
}

// Copy history: newest 6-gram match, draft anchor, stop truncation, window and row widths.
void run_copy_history() {
    using vf::flash_mtp::CopyHistory;
    CopyHistory h;
    const auto none = [](uint32_t) { return false; };
    std::array<uint32_t, 6> out{};
    CHECK(h.propose(9, 10, 6, out, none) == 0, "an empty history proposed copy rows");
    h.append(std::vector<uint32_t>{4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 30, 31, 4, 5, 6, 7, 8});
    struct Case {
        uint32_t tok0, draft1;
        int limit;
        std::optional<uint32_t> stop;
        std::vector<uint32_t> expected;
    };
    const Case cases[] = {
        {9, 10, 6, std::nullopt, {11, 12, 13, 30, 31, 4}},
        {9, 10, 2, std::nullopt, {11, 12}},
        {9, 10, 6, 13u, {11, 12}},
        {9, 10, 6, 11u, {}},
        {9, 99, 6, std::nullopt, {}},
        {50, 10, 6, std::nullopt, {}},
    };
    for (const auto& c : cases) {
        out.fill(0);
        const int count = h.propose(c.tok0, c.draft1, c.limit, out,
                                    [&](uint32_t token) { return c.stop && token == *c.stop; });
        CHECK(std::vector<uint32_t>(out.begin(), out.begin() + count) == c.expected,
              "copy rows after (%u, %u) limit %d", c.tok0, c.draft1, c.limit);
    }
    // A newer occurrence of the 6-gram takes priority. The slot chain still reaches the older
    // occurrence when only its continuation repeats the draft.
    h.append(std::vector<uint32_t>{9, 40, 4, 5, 6, 7, 8});
    const int older = h.propose(9, 10, 6, out, none);
    CHECK(older == 6 && out[0] == 11 && out[5] == 4, "the older match behind a newer one copied %d rows", older);
    const int newest = h.propose(9, 40, 6, out, none);
    CHECK(newest == 5 && out[0] == 4 && out[1] == 5 && out[2] == 6 && out[3] == 7 && out[4] == 8,
          "the newest match copied %d rows", newest);
    // A match whose tokens left the window is gone.
    std::vector<uint32_t> filler(static_cast<size_t>(CopyHistory::window));
    std::iota(filler.begin(), filler.end(), 100000u);
    h.append(filler);
    h.append(std::vector<uint32_t>{4, 5, 6, 7, 8});
    CHECK(h.propose(9, 40, 6, out, none) == 0, "a match outside the window proposed copy rows");
    // Widths grow 4, 6, 8 while every row commits and drop to 4 otherwise.
    const std::array<std::array<int, 3>, 7> steps{{{4, 4, 6}, {6, 6, 8}, {8, 8, 8}, {8, 7, 4}, {4, 4, 6},
                                                   {2, 2, 4}, {4, 1, 4}}};
    CHECK(h.level() == 4, "the first copy width is not 4");
    for (const auto& [rows, committed, level] : steps) {
        h.settle(rows, committed);
        CHECK(h.level() == level, "after %d of %d rows the width is %d, expected %d", committed, rows, h.level(),
              level);
    }
    std::printf("   copy history: %zu proposals, window eviction and %zu width steps checked\n", std::size(cases),
                steps.size());
}

// Trunk state only. The head folds committed rows in groups whose size depends on the step
// width, and only the trunk emits tokens.
void check_trunk(const vf::Session& a, const vf::Session& b) {
    for (size_t i = 0; i < a.layers.size(); ++i) {
        check_attention(a.layers[i].attention, b.layers[i].attention);
        const auto& pa = a.layers[i].ple;
        const auto& pb = b.layers[i].ple;
        CHECK(pa.token_history == pb.token_history && pa.hash_tables.has_value() == pb.hash_tables.has_value(),
              "PLE history or hash table presence differs");
        check_array(pa.conv_tail, pb.conv_tail, "PLE convolution tail");
    }
}

void check_nax_copy_draft(void* handle, const std::vector<uint32_t>& ids, int capacity) {
    if (!mx::metal::is_nax_available()) {
        return;
    }
    constexpr auto plan = vf::precision::c_verify_nax_qmv;
    constexpr std::array widths{4, 6, 8};
    constexpr int steps = 4 + 6 + 8 + 2;
    const int ctx = static_cast<int>(ids.size());
    CHECK(vf_text_model_has_nax_verify(handle), "candidate has no eligible Flash projections");
    const auto session = [&](bool mtp) {
        void* raw = nullptr;
        ok(vf_text_session_new_bounded(handle, capacity, &raw, error_buffer, sizeof(error_buffer)), "session");
        auto owned = std::unique_ptr<vf::Session, decltype(&vf_text_session_free)>(
            static_cast<vf::Session*>(raw), vf_text_session_free);
        if (mtp) {
            ok(vf_text_mtp_enable(owned.get(), error_buffer, sizeof(error_buffer)), "mtp enable");
        }
        return owned;
    };
    auto plain = session(false);
    std::vector<float> logits(vf::vocabulary);
    std::vector<uint32_t> greedy{prefill(plain.get(), ids, logits)};
    for (int at = 0; at < steps; ++at) {
        const auto pos = positions(ctx + at, 1);
        uint32_t next = 0;
        ok(vf_text_decode_p(plain.get(), &greedy.back(), pos.data(), 1, nullptr, 0, nullptr, logits.size(),
                            &next, plan, nullptr, error_buffer, sizeof(error_buffer)), "candidate plain decode");
        greedy.push_back(next);
    }
    plain.reset();

    auto copy = session(true);
    auto control = session(true);
    for (auto* lane : {copy.get(), control.get()}) {
        CHECK(prefill(lane, ids, logits) == greedy.front(), "different candidate MTP seed");
        uint32_t proposal = 0;
        ok(vf_text_mtp_draft(lane, greedy.front(), &proposal, error_buffer, sizeof(error_buffer)), "candidate draft");
    }
    const auto verify = [&](vf::Session& lane, int at, int max_rows, int expected) {
        vf::MtpStep result{};
        std::array<float, vf::flash_mtp::max_verify_rows> probabilities{};
        const auto before = vf::nax_verify_qmv::calls[expected];
        ok(vf_text_verify_mtp2(&lane, greedy[at], greedy[at + 1], ctx + at, max_rows, &result,
                               nullptr, logits.size(), plan, probabilities.data(), error_buffer,
                               sizeof(error_buffer)), "observed candidate copy verification");
        CHECK(result.count == static_cast<uint32_t>(expected) && vf::nax_verify_qmv::calls[expected] > before,
              "candidate verification committed %u rows, expected %d rows with NAX", result.count, expected);
        for (int row = 0; row < expected; ++row) {
            CHECK(result.tokens[row] == greedy[at + row + 1], "candidate token differs at row %d", row);
            CHECK(probabilities[row] > 0.0f && probabilities[row] <= 1.0f,
                  "invalid committed candidate probability at row %d", row);
        }
        return probabilities;
    };

    // Use distinct history tokens that cannot recur in the generated continuation.
    std::array<uint32_t, vf::flash_mtp::CopyHistory::ngram - 1> anchor{};
    uint32_t marker = vf::vocabulary - 1;
    for (auto& token : anchor) {
        while (std::find(greedy.begin(), greedy.end(), marker) != greedy.end()) {
            --marker;
        }
        token = marker--;
    }

    int at = 0;
    for (const int width : widths) {
        // Plant the six-token key, its draft and continuation, then leave the five
        // anchor tokens at the tail so the next input reconstructs the key.
        std::vector<uint32_t> plant(anchor.begin(), anchor.end());
        plant.insert(plant.end(), greedy.begin() + at, greedy.begin() + at + width);
        plant.insert(plant.end(), anchor.begin(), anchor.end());
        copy->flash_mtp->copy.append(plant);
        CHECK(copy->flash_mtp->copy.level() == width, "candidate has the wrong starting copy width");
        const auto wide = verify(*copy, at, vf::flash_mtp::max_verify_rows, width);
        for (int row = 0; row < width; row += 2) {
            const auto pair = verify(*control, at + row, 2, 2);
            for (int p = 0; p < 2; ++p) {
                CHECK(std::bit_cast<uint32_t>(wide[row + p]) == std::bit_cast<uint32_t>(pair[p]),
                      "candidate copy probability differs from the pair at row %d", row + p);
            }
        }
        at += width;
        check_trunk(*copy, *control);
    }
    const auto copy_tail = verify(*copy, at, 2, 2);
    const auto pair_tail = verify(*control, at, 2, 2);
    CHECK(std::memcmp(copy_tail.data(), pair_tail.data(), 2 * sizeof(float)) == 0,
          "candidate probabilities differ after returning to pair verification");
    check_trunk(*copy, *control);
}

// Copy rows against the pair-only control: every step's tokens equal plain greedy decode and
// the trunk equals the control's at the same length, at 0 ULP.
int run_copy_draft(const Geo& g, int ctx) {
    mx::set_cache_limit(size_t{512} << 20);
    auto* handle = make_model(g, true);
    auto& model = *static_cast<vf::Model*>(handle);
    auto& w = model.weights;
    constexpr int block = vf::attention_detail::block_size;
    constexpr int greedy_len = 112;
    const auto ids = prompt(ctx, 211);
    std::vector<float> logits(vf::vocabulary);
    const int capacity = ctx + greedy_len + 16;

    void* raw = nullptr;
    ok(vf_text_session_new_bounded(handle, capacity, &raw, error_buffer, sizeof(error_buffer)), "session");
    std::vector<uint32_t> G{prefill(raw, ids, logits)};
    for (int i = 0; i + 1 < greedy_len; ++i) {
        G.push_back(decode(raw, G.back(), ctx + i, logits));
    }
    vf_text_session_free(raw);
    auto seed = [&] {
        void* s = nullptr;
        ok(vf_text_session_new_bounded(handle, capacity, &s, error_buffer, sizeof(error_buffer)), "session");
        ok(vf_text_mtp_enable(s, error_buffer, sizeof(error_buffer)), "mtp enable");
        CHECK(prefill(s, ids, logits) == G[0], "different MTP seed");
        uint32_t proposal = 0;
        ok(vf_text_mtp_draft(s, G[0], &proposal, error_buffer, sizeof(error_buffer)), "draft");
        return static_cast<vf::Session*>(s);
    };
    auto* control = seed();
    auto* copy = seed();
    constexpr uint32_t poisoned = 248111;
    CHECK(std::find(G.begin(), G.end(), poisoned) == G.end(), "poison overlaps a greedy token");
    const auto wrong = [&](uint32_t token) { return (token + 7) % 248000; };
    const auto* previous = std::getenv("VESPERFORGE_COPY_DRAFT");
    const std::optional<std::string> copy_setting = previous ? std::make_optional(std::string(previous)) : std::nullopt;
    setenv("VESPERFORGE_COPY_DRAFT", "1", 1);
    const auto scope = [&] {
        return vf::precision::Scope(vf::call_context(&model, vf::precision::exact, vf::precision::Phase::decode,
                                                     nullptr, 0));
    };

    std::vector<uint32_t> inputs = ids;  // Trunk inputs of the copy session.
    int at = 0, control_at = 0;          // Committed tokens. The next input is G[at].
    int steps = 0, crossed_two = 0;
    const auto checked = vf::flash_mtp::checked_steps;
    const auto sync = [&](const char* what) {
        while (control_at < at) {
            const bool pair = at - control_at >= 2 && !control->stops(G[control_at + 1]);
            vf::MtpStep step{};
            {
                auto guard = scope();
                vf::verify_flash_mtp2(*control, G[control_at], pair ? G[control_at + 1] : wrong(G[control_at + 1]),
                                      ctx + control_at, step, {}, 2);
            }
            CHECK(step.count == (pair ? 2u : 1u), "%s: control committed %u rows", what, step.count);
            control_at += static_cast<int>(step.count);
            ++steps;
        }
        CHECK(control_at == at, "%s: the control passed the copy session", what);
        check_trunk(*control, *copy);
    };
    const auto commit = [&](const vf::MtpStep& step, std::span<const uint32_t> rows, const char* what) {
        for (uint32_t k = 0; k < step.count; ++k) {
            CHECK(step.tokens[k] == G[at + 1 + k], "%s: token %u differs from greedy decode", what, k);
        }
        crossed_two += (ctx + at) / block + 2 <= (ctx + at + static_cast<int>(rows.size())) / block &&
                       step.count < rows.size();
        inputs.insert(inputs.end(), rows.begin(), rows.begin() + step.count);
        at += static_cast<int>(step.count);
        ++steps;
        sync(what);
    };

    // Explicit rows: full acceptance, rejection after row j, a terminal token at row m.
    struct RowCase {
        int rows, reject, stop;
    };
    const RowCase row_cases[] = {{4, -1, -1}, {6, -1, -1}, {8, -1, -1}, {8, 0, -1}, {8, 1, -1}, {8, 2, -1},
                                 {8, 3, -1}, {8, 5, -1}, {6, 3, -1}, {4, 2, -1}, {8, -1, 3}, {6, -1, 5}};
    for (const auto& c : row_cases) {
        std::vector<uint32_t> rows(G.begin() + at, G.begin() + at + c.rows);
        int expected = c.rows;
        if (c.reject >= 0) {
            rows[c.reject + 1] = wrong(rows[c.reject + 1]);
            expected = c.reject + 1;
        }
        if (c.stop >= 0) {
            CHECK(std::find(rows.begin() + 1, rows.begin() + c.stop, rows[c.stop]) == rows.begin() + c.stop,
                  "the terminal token repeats before row %d", c.stop);
            copy->stop_ids = control->stop_ids = {rows[c.stop]};
            expected = c.stop;
        }
        vf::MtpStep step{};
        const auto head_steps = copy->flash_mtp->stats.verify_steps;
        {
            auto guard = scope();
            vf::verify_flash_mtp_rows(*copy, rows, ctx + at, step, {});
        }
        CHECK(step.count == static_cast<uint32_t>(expected), "%d rows, reject %d, stop %d: %u rows committed",
              c.rows, c.reject, c.stop, step.count);
        CHECK(copy->flash_mtp->stats.verify_steps == head_steps + 1 && copy->flash_mtp->pending_position ==
              ctx + at + static_cast<int>(step.count) - 1, "head timeline after %d rows", c.rows);
        commit(step, rows, "explicit rows");
        copy->stop_ids.clear();
        control->stop_ids.clear();
    }
    CHECK(copy->flash_mtp->copy.length() == static_cast<int64_t>(inputs.size()),
          "copy history holds %lld inputs, the trunk %zu", static_cast<long long>(copy->flash_mtp->copy.length()),
          inputs.size());

    // A non-finite row anywhere restores the trunk and leaves the head untouched.
    const auto scales_name = std::string(vf::embedding_name) + ".scales";
    const auto original_scales = w.get(scales_name);
    auto poison = mx::slice_update(
        original_scales,
        mx::full({1, original_scales.shape(1)}, std::numeric_limits<float>::quiet_NaN(), original_scales.dtype()),
        {poisoned, 0}, {poisoned + 1, original_scales.shape(1)});
    mx::eval(poison);
    w.tensors.insert_or_assign(scales_name, poison);
    for (const auto& [rows_count, row] : std::array<std::pair<int, int>, 4>{{{4, 2}, {6, 5}, {8, 1}, {8, 7}}}) {
        std::vector<uint32_t> rows(G.begin() + at, G.begin() + at + rows_count);
        rows[row] = poisoned;
        const auto totals = mtp_stats(vf::flash_mtp::totals);
        const auto stats = mtp_stats(copy->flash_mtp->stats);
        const int head_length = copy->flash_mtp->attention.kv_length;
        const auto history = copy->flash_mtp->copy.length();
        vf::MtpStep step{};
        bool nonfinite = false;
        try {
            auto guard = scope();
            vf::verify_flash_mtp_rows(*copy, rows, ctx + at, step, {});
        } catch (const vf::NonFiniteMtpLogits&) {
            nonfinite = true;
        }
        CHECK(nonfinite && step.count == 0, "%d rows poisoned at row %d committed", rows_count, row);
        CHECK(mtp_stats(vf::flash_mtp::totals) == totals && mtp_stats(copy->flash_mtp->stats) == stats &&
              copy->flash_mtp->attention.kv_length == head_length && copy->flash_mtp->copy.length() == history &&
              copy->flash_mtp->valid && copy->flash_mtp->pending_position == ctx + at - 1,
              "non-finite rows changed the head");
        check_trunk(*control, *copy);
    }
    w.tensors.insert_or_assign(scales_name, original_scales);

    // Copy proposals from the history. Each step plants (last five inputs, tok0, draft1,
    // continuation) and then the same five inputs, so the newest match of the current
    // 6-gram is the planted span.
    struct CopyCase {
        int max_rows;
        int bad = -1;             // Continuation index holding a wrong token.
        bool copy_on = true;
        int stop = -1;            // Row whose input ends the request.
        bool anchored = true;     // The planted draft equals the head's draft.
        uint32_t expected = 0;    // Committed rows.
        int level = 0;            // Width after the step.
    };
    const CopyCase copy_cases[] = {
        {8, -1, true, -1, true, 4, 6}, {8, -1, true, -1, true, 6, 8}, {8, -1, true, -1, true, 8, 8},
        {8, 2, true, -1, true, 4, 4},  {5, -1, true, -1, true, 4, 6}, {7, -1, true, -1, true, 6, 8},
        {7, -1, true, -1, true, 6, 8}, {3, -1, true, -1, true, 2, 4}, {8, -1, false, -1, true, 2, 4},
        {8, -1, true, 3, true, 2, 4},  {8, -1, true, -1, false, 2, 4},
    };
    for (const auto& c : copy_cases) {
        const uint32_t tok0 = G[at], draft1 = G[at + 1];
        if (!c.anchored) {
            // Earlier plants repeat this 6-gram with the head's draft, and the slot chain would
            // reach them behind the wrong plant. Keep only the committed inputs.
            copy->flash_mtp->copy.rebuild(inputs);
        }
        std::vector<uint32_t> plant(inputs.end() - 5, inputs.end());
        plant.push_back(tok0);
        plant.push_back(c.anchored ? draft1 : wrong(draft1));
        for (int k = 0; k < 6; ++k) {
            plant.push_back(k == c.bad ? wrong(G[at + 2 + k]) : G[at + 2 + k]);
        }
        plant.insert(plant.end(), inputs.end() - 5, inputs.end());
        copy->flash_mtp->copy.append(plant);
        if (c.stop >= 0) {
            copy->stop_ids = control->stop_ids = {G[at + c.stop]};
        }
        setenv("VESPERFORGE_COPY_DRAFT", c.copy_on ? "1" : "0", 1);
        const auto planted = copy->flash_mtp->copy.length();
        vf::MtpStep step{};
        {
            auto guard = scope();
            vf::verify_flash_mtp2(*copy, tok0, draft1, ctx + at, step, {}, c.max_rows);
        }
        CHECK(step.count == c.expected && copy->flash_mtp->copy.level() == c.level,
              "max rows %d, bad %d, copy %d, stop %d, anchored %d: %u rows, width %d", c.max_rows, c.bad,
              c.copy_on, c.stop, c.anchored, step.count, copy->flash_mtp->copy.level());
        CHECK(copy->flash_mtp->copy.length() == planted + step.count, "the step appended %lld inputs for %u rows",
              static_cast<long long>(copy->flash_mtp->copy.length() - planted), step.count);
        std::vector<uint32_t> rows(G.begin() + at, G.begin() + at + step.count);
        commit(step, rows, "copy rows");
        copy->stop_ids.clear();
        control->stop_ids.clear();
    }
    setenv("VESPERFORGE_COPY_DRAFT", "1", 1);
    CHECK(at + vf::flash_mtp::max_verify_rows <= greedy_len, "the greedy reference is too short");
    CHECK(crossed_two > 0, "no rejected step crossed two QSA blocks");
    CHECK(!vf::flash_mtp_check() || vf::flash_mtp::checked_steps == checked + steps,
          "the plain replay checked %llu of %d steps",
          static_cast<unsigned long long>(vf::flash_mtp::checked_steps - checked), steps);

    vf_text_session_free(copy);
    vf_text_session_free(control);
    if (ctx == 15) {
        check_nax_copy_draft(handle, ids, capacity);
    }
    if (copy_setting) {
        setenv("VESPERFORGE_COPY_DRAFT", copy_setting->c_str(), 1);
    } else {
        unsetenv("VESPERFORGE_COPY_DRAFT");
    }
    vf_text_model_free(handle);
    std::printf("   copy rows at context %d: %zu row cases, 4 non-finite cases and %zu proposals at 0 ULP\n", ctx,
                std::size(row_cases), std::size(copy_cases));
    return 0;
}

// MTP decode bench: batched verification steps at widths 1, 2 and 4 on the same trunk
// (synthetic drafts are rarely accepted; tokens/s at acceptance a is W * (1 + a) / step).
int run_bench_mtp(const Geo& g, int ctx, int ticks) {
    mx::set_default_device(mx::Device::gpu);
    mx::set_cache_limit(size_t{512} << 20);
    auto* handle = make_model(g, true);
    std::vector<float> logits(vf::vocabulary);
    std::vector<void*> sessions;
    std::vector<uint32_t> tok, draft;
    std::vector<int> pos;
    for (int lane = 0; lane < 4; ++lane) {
        void* s = nullptr;
        ok(vf_text_session_new_bounded(handle, ctx + 4096, &s, error_buffer, sizeof(error_buffer)), "session");
        ok(vf_text_mtp_enable(s, error_buffer, sizeof(error_buffer)), "mtp enable");
        const auto ids = prompt(ctx - 37 * lane, 10 + lane);
        tok.push_back(prefill(s, ids, logits));
        uint32_t d = 0;
        ok(vf_text_mtp_draft(s, tok.back(), &d, error_buffer, sizeof(error_buffer)), "draft");
        draft.push_back(d);
        pos.push_back(static_cast<int>(ids.size()));
        sessions.push_back(s);
    }
    std::printf("   layers %d, ctx %d, MTP sessions prefilled\n", trunk_layers, ctx);
    for (int width : {1, 2, 4}) {
        double total = 0, cpu = 0;
        int committed = 0;
        for (int step = 0; step < ticks + 3; ++step) {
            std::vector<vf::MtpLane> lanes;
            for (int lane = 0; lane < width; ++lane) {
                lanes.push_back({static_cast<vf::Session*>(sessions[lane]), tok[lane], draft[lane], pos[lane]});
            }
            std::vector<vf::MtpStep> out(width);
            const auto t0 = Clock::now();
            const auto c0 = std::clock();
            ok(vf_flash_verify_mtp2_batch(lanes.data(), width, out.data(), 0, nullptr, error_buffer, sizeof(error_buffer)),
               "batch verify");
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            if (step >= 3) {
                total += ms;
                cpu += 1000.0 * double(std::clock() - c0) / CLOCKS_PER_SEC;
            }
            for (int lane = 0; lane < width; ++lane) {
                tok[lane] = out[lane].tokens[out[lane].count - 1];
                pos[lane] += out[lane].count;
                draft[lane] = out[lane].draft;
                committed += step >= 3 ? out[lane].count : 0;
            }
        }
        const double per = total / ticks;
        std::printf("   MTP W=%d: %.3f ms/step (cpu %.3f), accepted %.2f/lane; at a=0.826: %.1f tok/s\n",
                    width, per, cpu / ticks, double(committed) / ticks / width - 1.0,
                    1000.0 * width * 1.826 / per);
    }
    for (auto* s : sessions) vf_text_session_free(s);
    vf_text_model_free(handle);
    return 0;
}

// ----------------------------------------------------------------------------------------
// Prefill MoE on the NAX shared-tile schedules (M5): every (gate/up, down) plan the A3B and
// 80B chunk widths pick, then whole routed layers at 1,024 / 2,048 / 4,096 rows against the
// stock sorted gather_qmm route, bit for bit.

int run_seg(const Geo& g) {
    mx::set_default_device(mx::Device::gpu);
    if (!mx::metal::is_nax_available()) {
        std::printf("   no NAX on this device: seg route skipped (stock route stays)\n");
        return 0;
    }
    namespace gp = vf::glm_prefill_moe;
    for (int rows : {1024, 2048, 4096}) {
        const int routes = rows * g.top_k;
        const auto gate_plan = gp::plan_for(routes, g.experts, g.hidden, g.inner * 2);
        const auto down_plan = gp::plan_for(routes, g.experts, g.inner, g.hidden);
        const bool ok_probe = vf::flash_prefill_seg::qualify(
            {gate_plan, down_plan, g.hidden, g.inner, 64, 64, 4, 4});
        std::printf("   rows %d: gate/up plan {sched %d, bm %d, bk %d, gx %d}, down {sched %d, bm %d, bk %d, gx %d}: "
                    "probe %s\n", rows, gate_plan.sched, gate_plan.bm, gate_plan.bk, gate_plan.gx,
                    down_plan.sched, down_plan.bm, down_plan.bk, down_plan.gx, ok_probe ? "exact" : "FAILED");
        CHECK(ok_probe, "seg probe at %d rows", rows);
    }
    Weights w;
    const std::string prefix = "m.switch_mlp";
    affine(w, prefix + ".gate_proj", {g.experts, g.inner, g.hidden}, 64, 4, 71);
    affine(w, prefix + ".up_proj", {g.experts, g.inner, g.hidden}, 64, 4, 72);
    affine(w, prefix + ".down_proj", {g.experts, g.hidden, g.inner}, 64, 4, 73);
    // A request takes only the plan pairs the load probed.
    vf::flash_prefill_seg::prewarm(w, prefix, g.hidden, g.top_k);
    const auto probes = vf::flash_prefill_seg::usage.probes;
    for (int rows : {1024, 2048, 4096}) {
        auto x = normal({rows, g.hidden}, 80 + rows, 1.0f);
        auto logits = normal({rows, g.experts}, 90 + rows, 1.0f);
        auto selected = mx::astype(mx::slice(mx::argsort(logits, -1), {0, g.experts - g.top_k},
                                             {rows, g.experts}), mx::uint32);
        auto flat = mx::reshape(selected, {-1});
        auto order = mx::argsort(flat);
        auto ids = mx::take(flat, order, 0);
        auto row_map = mx::astype(mx::floor_divide(order, Array(g.top_k, mx::uint32)), mx::uint32);
        auto input = mx::expand_dims(mx::take(x, row_map, 0), 1);
        auto up = w.expert(input, ids, prefix + ".up_proj", true);
        auto gate = w.expert(input, ids, prefix + ".gate_proj", true);
        auto stock = w.expert(gate * mx::sigmoid(gate) * up, ids, prefix + ".down_proj", true);
        auto fused = vf::flash_prefill_seg::routed(w, prefix, x, ids, row_map);
        CHECK(fused.has_value(), "seg route declined %d rows", rows);
        if (fused) {
            mx::eval(stock, *fused);
            const auto diff = mismatches(*fused, stock);
            std::printf("   routed layer, %d rows (%d routes): %llu element(s) differ\n", rows, rows * g.top_k,
                        (unsigned long long)diff);
            CHECK(diff == 0, "seg routed layer differs at %d rows", rows);
            // Timing: stock vs seg, 10 layers' worth.
            for (int mode = 0; mode < 2; ++mode) {
                std::vector<Array> outs;
                const auto t0 = Clock::now();
                for (int r = 0; r < 10; ++r) {
                    if (mode) {
                        outs.push_back(*vf::flash_prefill_seg::routed(w, prefix, x, ids, row_map));
                    } else {
                        auto u2 = w.expert(input, ids, prefix + ".up_proj", true);
                        auto g2 = w.expert(input, ids, prefix + ".gate_proj", true);
                        outs.push_back(w.expert(g2 * mx::sigmoid(g2) * u2, ids, prefix + ".down_proj", true));
                    }
                }
                mx::eval(outs);
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / 10;
                std::printf("     %s: %.3f ms/layer (%.0f tok/s/layer-equivalent)\n", mode ? "seg" : "stock", ms,
                            rows / ms * 1000.0);
            }
        }
    }
    CHECK(vf::flash_prefill_seg::usage.probes == probes, "a routed layer probed after the prewarm");
    return 0;
}

// ----------------------------------------------------------------------------------------
// Cross-lane sparse QSA decode: the W-lane selector and W-lane indexed attention kernels
// against their one-lane kernels (bitwise, any GPU), then batch decode ticks of W = 4, 3, 2
// lanes against one-lane decodes (tokens and margins, bitwise) with the batched route on.

Array one_lane_indexed(const Array& q, const Array& k, const Array& v, const Array& indices) {
    namespace qid = vf::qsa_indexed_decode;
    static const auto first = mx::fast::metal_kernel(
        "w125_indexed_decode_1", {"queries", "keys", "values", "indices"},
        {"partials", "sums", "maxs"}, qid::partials_source(), "", false);
    static const auto second = mx::fast::metal_kernel(
        "w125_indexed_decode_2", {"partials", "sums", "maxs"}, {"out"},
        vf::omlx_qsa::indexed_decode_reduce, "", true);
    const int heads = q.shape(1), gqa = heads / qid::kv_heads;
    const mx::Shape sums_shape{heads, qid::blocks};
    const auto partial = first({q, k, v, indices}, {{heads, qid::blocks, qid::head_dim}, sums_shape, sums_shape},
        {q.dtype(), mx::float32, mx::float32}, {32 * qid::kv_heads, gqa, qid::blocks}, {32, gqa, 1},
        {{"BLOCKS", qid::blocks}, {"T", q.dtype()}, {"GQA", gqa}}, std::nullopt, false, {});
    return second(partial, {{1, heads, qid::head_dim}}, {q.dtype()}, {1024 * heads, 1, 1}, {1024, 1, 1},
                  {{"BLOCKS", qid::blocks}, {"D", qid::head_dim}, {"T", q.dtype()}}, std::nullopt, false, {})[0];
}

int run_wide_qsa_lanes() {
    using namespace vf::attention_detail;
    namespace fbq = vf::flash_batch_qsa;
    namespace fqk = vf::flash_batch_qk_prep;
    namespace fm = vf::flash_mtp;
    namespace qp = vf::qsa_paged;

    struct ScopedEnv {
        const char* name;
        bool had = false;
        std::string saved;
        ScopedEnv(const char* key, const char* value) : name(key) {
            if (const char* prev = std::getenv(name)) {
                had = true;
                saved = prev;
            }
            if (value) setenv(name, value, 1);
            else unsetenv(name);
        }
        ~ScopedEnv() {
            if (had) setenv(name, saved.c_str(), 1);
            else unsetenv(name);
        }
    };

    struct PagedBacker {
        Array keys;
        Array values;
        int length = 0;
        bool fail_once = false;
    };
    const auto fault_from_backer = [](void* ctx, const qp::CellRequest* reqs, size_t count,
                                      uint8_t* const* outs) -> bool {
        auto* backer = static_cast<PagedBacker*>(ctx);
        if (backer->fail_once) {
            backer->fail_once = false;
            return false;
        }
        for (size_t i = 0; i < count; ++i) {
            const int page = static_cast<int>(reqs[i].block_index) * qp::pages_per_block +
                             static_cast<int>(reqs[i].cell_index);
            const int start = page * qp::page_rows;
            if (start >= backer->length) {
                std::memset(outs[i], 0, qp::cell_bytes);
                continue;
            }
            const int valid = std::min(qp::page_rows, backer->length - start);
            if (valid < qp::page_rows) {
                std::memset(outs[i], 0, qp::cell_bytes);
            }
            qp::copy_plane(outs[i], qp::page_rows, 0, backer->keys.data<uint8_t>(),
                           backer->keys.shape(1), start, valid);
            qp::copy_plane(outs[i] + qp::plane_bytes, qp::page_rows, 0, backer->values.data<uint8_t>(),
                           backer->values.shape(1), start, valid);
        }
        return true;
    };

    const std::string prefix = "layer.self_attn";
    vf::Weights w;
    w.tensors.emplace(prefix + ".q_norm.weight", normal({full_head_dim}, 9001, 0.5f));
    w.tensors.emplace(prefix + ".k_norm.weight", normal({full_head_dim}, 9002, 0.5f));
    w.tensors.emplace(prefix + ".indexer.q_layernorm.weight", normal({index_head_dim}, 9003, 0.5f));
    w.tensors.emplace(prefix + ".indexer.k_layernorm.weight", normal({index_head_dim}, 9004, 0.5f));
    const RotaryEmbedding rotary(false);

    const auto make_lane_cache = [&](int past, uint64_t seed, bool paged) {
        vf::AttentionCache cache;
        const int cap = ((past + 32 + qp::page_rows - 1) / qp::page_rows) * qp::page_rows;
        const int blocks = past / block_size;
        const int tail = past % block_size;
        auto k = mx::contiguous(normal({kv_heads, cap, full_head_dim}, seed, 0.5f));
        auto v = mx::contiguous(normal({kv_heads, cap, full_head_dim}, seed + 1, 0.5f));
        auto ik = mx::contiguous(normal({blocks, index_head_dim}, seed + 2, 0.5f));
        mx::eval(k, v, ik);
        cache.kv_length = past;
        cache.index_keys = ik;
        cache.index_bank_rows = blocks;
        cache.max_capacity = cap;
        cache.qk_scales = vf::flash_qk_prep::centered_scales(
            w.get(prefix + ".q_norm.weight"), w.get(prefix + ".k_norm.weight"),
            w.get(prefix + ".indexer.q_layernorm.weight"));
        if (tail > 0) {
            cache.index_tail = mx::contiguous(normal({tail, index_head_dim}, seed + 3, 0.5f));
            auto tp = mx::reshape(mx::arange(past - tail, past, mx::int32), {tail, 1});
            cache.index_tail_positions = mx::contiguous(mx::concatenate({tp, tp, tp}, 1));
            mx::eval(*cache.index_tail, *cache.index_tail_positions);
        }
        if (paged) {
            const int cold_len = (past / qp::page_rows) * qp::page_rows;
            auto backer = std::make_shared<PagedBacker>(PagedBacker{k, v, cold_len});
            const int pages = (cap / qp::page_rows) + 4;
            cache.paged = std::make_shared<qp::Pool>(pages, cold_len, 0u, fault_from_backer, backer);
            if (past > cold_len) {
                auto k_tail = mx::slice(k, {0, cold_len, 0}, {kv_heads, past, full_head_dim});
                auto v_tail = mx::slice(v, {0, cold_len, 0}, {kv_heads, past, full_head_dim});
                cache.paged->append(k_tail, v_tail, cold_len);
            }
        } else {
            cache.keys = std::move(k);
            cache.values = std::move(v);
        }
        return cache;
    };

    const auto make_inputs = [&](int total_rows, int qh, const std::vector<int>& pasts, int rpl, uint64_t seed) {
        FullInputs in{
            normal({total_rows, qh * 2 * full_head_dim}, seed, 0.5f),
            normal({total_rows, kv_heads * full_head_dim}, seed + 1, 0.5f),
            normal({total_rows, kv_heads * full_head_dim}, seed + 2, 0.5f),
            normal({total_rows, (index_heads + 1) * index_head_dim}, seed + 3, 0.5f),
        };
        std::vector<int32_t> pos_vals;
        pos_vals.reserve(static_cast<size_t>(total_rows) * 3);
        for (size_t n = 0; n < pasts.size(); ++n) {
            for (int r = 0; r < rpl; ++r) {
                const int32_t p = pasts[n] + r;
                pos_vals.push_back(p);
                pos_vals.push_back(p);
                pos_vals.push_back(p);
            }
        }
        Array positions(pos_vals.data(), {total_rows, 3}, mx::int32);
        return std::pair<FullInputs, Array>{std::move(in), std::move(positions)};
    };

    const auto run_per_row_reference = [&](const FullInputs& inputs, const Array& positions,
                                           int first, int rpl, vf::AttentionCache& ref_cache,
                                           std::vector<vf::AttentionCache>& ref_snaps) {
        std::vector<Array> row_outs;
        row_outs.reserve(rpl);
        ref_snaps.resize(rpl - 1);
        for (int r = 0; r < rpl; ++r) {
            row_outs.push_back(full_attention_state(
                w, prefix, inputs.segment(first + r, 1),
                mx::slice(positions, {first + r, 0}, {first + r + 1, 3}),
                ref_cache, rotary, false, true, true));
            if (r + 1 < rpl) {
                ref_snaps[r] = ref_cache;
            }
        }
        return mx::concatenate(std::move(row_outs), 0);
    };

    int cases = 0;
    uint64_t seed = 9100;
    for (const int qh : {16, 24}) {
        for (const bool paged : {false, true}) {
            for (const int width : {2, 4}) {
                for (const int rpl : {4, 6, 8}) {
                    std::vector<int> pasts(width);
                    std::vector<vf::AttentionCache> ref_caches, batch_caches;
                    ref_caches.reserve(width);
                    batch_caches.reserve(width);
                    for (int n = 0; n < width; ++n) {
                        pasts[n] = 2051 + n * 7 + (n % 2) * 19 + (paged ? 32 : 0);
                        ref_caches.push_back(make_lane_cache(pasts[n], seed + n * 10, false));
                        batch_caches.push_back(make_lane_cache(pasts[n], seed + n * 10, paged));
                    }
                    seed += 100;
                    const int total_rows = width * rpl;
                    auto [inputs, positions] = make_inputs(total_rows, qh, pasts, rpl, seed);
                    seed += 10;

                    std::vector<Array> ref_outs;
                    std::vector<std::vector<vf::AttentionCache>> ref_snaps(width);
                    for (int n = 0; n < width; ++n) {
                        ref_outs.push_back(run_per_row_reference(
                            inputs, positions, n * rpl, rpl, ref_caches[n], ref_snaps[n]));
                    }
                    auto expected = mx::concatenate(std::move(ref_outs), 0);

                    std::vector<vf::AttentionCache*> ptrs(width);
                    for (int n = 0; n < width; ++n) ptrs[n] = &batch_caches[n];
                    std::vector<std::vector<vf::AttentionCache>> batch_snaps(width);
                    for (int n = 0; n < width; ++n) batch_snaps[n].resize(rpl - 1);

                    const uint64_t before_wide = fm::wide_lane_layers[width];
                    const uint64_t before_sel = fbq::select_calls[width];
                    const uint64_t before_attn = fbq::attention_calls[width];
                    const uint64_t before_qk = fqk::dispatches[total_rows];
                    auto actual = fm::full_attention_rows_lanes(
                        w, prefix, inputs, positions, ptrs, rpl, rotary, false,
                        [&](int lane, int r, const vf::AttentionCache& c) { batch_snaps[lane][r] = c; });
                    CHECK(actual.has_value(),
                          "full_attention_rows_lanes returned nullopt (W=%d rpl=%d qh=%d paged=%d)",
                          width, rpl, qh, paged);
                    if (!actual.has_value()) {
                        return 1;
                    }
                    CHECK(fm::wide_lane_layers[width] == before_wide + 1,
                          "wide_lane_layers[%d] did not increment", width);
                    CHECK(fbq::select_calls[width] == before_sel + 1,
                          "select_calls[%d] did not increment", width);
                    if (vf::qsa_indexed_decode::matches_stock_plan()) {
                        CHECK(fbq::attention_calls[width] == before_attn + 1,
                              "attention_calls[%d] did not increment", width);
                    }
                    CHECK(fqk::dispatches[total_rows] == before_qk + 1,
                          "flash_batch_qk_prep::dispatches[%d] did not increment", total_rows);
                    CHECK(mismatches(*actual, expected) == 0,
                          "full_attention_rows_lanes output differs (W=%d rpl=%d qh=%d paged=%d)",
                          width, rpl, qh, paged);
                    for (int n = 0; n < width; ++n) {
                        check_attention(batch_caches[n], ref_caches[n]);
                        for (int r = 0; r < rpl - 1; ++r) {
                            check_attention(batch_snaps[n][r], ref_snaps[n][r]);
                        }
                    }
                    ++cases;
                }
            }
        }
    }

    // W=3 mixed contiguous + paged layout with savepoint restore and divergent continuation.
    {
        constexpr int width = 3;
        constexpr int rpl = 4;
        const std::array<bool, width> is_paged{false, true, false};
        const std::vector<int> pasts{2051, 2085, 2063};
        std::vector<vf::AttentionCache> ref_caches, batch_caches;
        for (int n = 0; n < width; ++n) {
            ref_caches.push_back(make_lane_cache(pasts[n], seed + n * 10, false));
            batch_caches.push_back(make_lane_cache(pasts[n], seed + n * 10, is_paged[n]));
        }
        seed += 100;
        auto [inputs, positions] = make_inputs(width * rpl, 16, pasts, rpl, seed);
        seed += 10;

        std::vector<Array> ref_outs;
        std::vector<std::vector<vf::AttentionCache>> ref_snaps(width);
        for (int n = 0; n < width; ++n) {
            ref_outs.push_back(run_per_row_reference(
                inputs, positions, n * rpl, rpl, ref_caches[n], ref_snaps[n]));
        }
        auto expected = mx::concatenate(std::move(ref_outs), 0);

        std::array<vf::AttentionCache*, width> ptrs{&batch_caches[0], &batch_caches[1], &batch_caches[2]};
        std::vector<std::vector<vf::transaction::AttentionMark>> batch_marks(width);
        for (int n = 0; n < width; ++n) batch_marks[n].resize(rpl - 1);
        auto actual = fm::full_attention_rows_lanes(
            w, prefix, inputs, positions, ptrs, rpl, rotary, false,
            [&](int lane, int r, const vf::AttentionCache& c) {
                batch_marks[lane][r] = vf::transaction::capture(c);
            });
        CHECK(actual.has_value(), "W=3 mixed layout returned nullopt");
        if (!actual.has_value()) {
            return 1;
        }
        CHECK(mismatches(*actual, expected) == 0, "W=3 mixed layout output differs");
        for (int n = 0; n < width; ++n) {
            check_attention(batch_caches[n], ref_caches[n]);
        }

        // Restore each lane to intermediate savepoint r=1 and append different tokens.
        constexpr int keep_r = 1;
        std::vector<int> next_pasts(width);
        for (int n = 0; n < width; ++n) {
            vf::transaction::restore(batch_caches[n], batch_marks[n][keep_r]);
            ref_caches[n] = ref_snaps[n][keep_r];
            next_pasts[n] = pasts[n] + keep_r + 1;
            check_attention(batch_caches[n], ref_caches[n]);
        }
        auto [next_inputs, next_positions] = make_inputs(width * rpl, 16, next_pasts, rpl, seed + 55);
        seed += 100;
        std::vector<Array> next_ref_outs;
        std::vector<std::vector<vf::AttentionCache>> next_ref_snaps(width);
        for (int n = 0; n < width; ++n) {
            next_ref_outs.push_back(run_per_row_reference(
                next_inputs, next_positions, n * rpl, rpl, ref_caches[n], next_ref_snaps[n]));
        }
        auto next_expected = mx::concatenate(std::move(next_ref_outs), 0);
        auto next_actual = fm::full_attention_rows_lanes(
            w, prefix, next_inputs, next_positions, ptrs, rpl, rotary, false,
            [&](int, int, const vf::AttentionCache&) {});
        CHECK(next_actual.has_value(), "W=3 mixed layout continuation returned nullopt");
        if (!next_actual.has_value()) {
            return 1;
        }
        CHECK(mismatches(*next_actual, next_expected) == 0,
              "W=3 mixed layout post-rollback continuation differs");
        for (int n = 0; n < width; ++n) {
            check_attention(batch_caches[n], ref_caches[n]);
        }
        ++cases;
    }

    // Exception safety: lane 0 contiguous + lane 1 paged cold read throws CellReadError.
    // Unwind must restore lane 0's cache handle so transaction rollback and retry stay 0-ULP.
    {
        constexpr int width = 2;
        constexpr int rpl = 4;
        const std::vector<int> pasts{2051, 2051};
        vf::AttentionCache ref0 = make_lane_cache(pasts[0], seed, false);
        vf::AttentionCache ref1 = make_lane_cache(pasts[1], seed + 10, false);
        vf::AttentionCache lane0 = make_lane_cache(pasts[0], seed, false);
        vf::AttentionCache lane1;
        {
            const int past = pasts[1];
            const int cap = ((past + 32 + qp::page_rows - 1) / qp::page_rows) * qp::page_rows;
            const int blocks = past / block_size;
            const int tail = past % block_size;
            auto k = mx::contiguous(normal({kv_heads, cap, full_head_dim}, seed + 10, 0.5f));
            auto v = mx::contiguous(normal({kv_heads, cap, full_head_dim}, seed + 11, 0.5f));
            auto ik = mx::contiguous(normal({blocks, index_head_dim}, seed + 12, 0.5f));
            mx::eval(k, v, ik);
            lane1.kv_length = past;
            lane1.index_keys = ik;
            lane1.index_bank_rows = blocks;
            lane1.max_capacity = cap;
            lane1.qk_scales = vf::flash_qk_prep::centered_scales(
                w.get(prefix + ".q_norm.weight"), w.get(prefix + ".k_norm.weight"),
                w.get(prefix + ".indexer.q_layernorm.weight"));
            if (tail > 0) {
                lane1.index_tail = mx::contiguous(normal({tail, index_head_dim}, seed + 13, 0.5f));
                auto tp = mx::reshape(mx::arange(past - tail, past, mx::int32), {tail, 1});
                lane1.index_tail_positions = mx::contiguous(mx::concatenate({tp, tp, tp}, 1));
                mx::eval(*lane1.index_tail, *lane1.index_tail_positions);
            }
            const int cold_len = (past / qp::page_rows) * qp::page_rows;
            auto backer = std::make_shared<PagedBacker>(PagedBacker{k, v, cold_len, true});
            const int pages = (cap / qp::page_rows) + 4;
            lane1.paged = std::make_shared<qp::Pool>(pages, cold_len, 0u, fault_from_backer, backer);
            if (past > cold_len) {
                auto k_tail = mx::slice(k, {0, cold_len, 0}, {kv_heads, past, full_head_dim});
                auto v_tail = mx::slice(v, {0, cold_len, 0}, {kv_heads, past, full_head_dim});
                lane1.paged->append(k_tail, v_tail, cold_len);
            }
        }
        seed += 100;
        auto [inputs, positions] = make_inputs(width * rpl, 16, pasts, rpl, seed);
        seed += 10;

        const auto mark0 = vf::transaction::capture(lane0);
        const auto mark1 = vf::transaction::capture(lane1);
        std::array<vf::AttentionCache*, width> ptrs{&lane0, &lane1};
        bool threw_cell_error = false;
        try {
            (void)fm::full_attention_rows_lanes(
                w, prefix, inputs, positions, ptrs, rpl, rotary, false,
                [&](int, int, const vf::AttentionCache&) {});
        } catch (const qp::CellReadError&) {
            threw_cell_error = true;
        }
        CHECK(threw_cell_error, "paged cold read failure must throw CellReadError");
        CHECK(lane0.keys.has_value() && lane0.values.has_value(),
              "contiguous lane K/V handle vanished on exception unwind");
        vf::transaction::restore(lane0, mark0);
        vf::transaction::restore(lane1, mark1);

        std::vector<vf::AttentionCache> ref_snaps0, ref_snaps1;
        auto exp0 = run_per_row_reference(inputs, positions, 0, rpl, ref0, ref_snaps0);
        auto exp1 = run_per_row_reference(inputs, positions, rpl, rpl, ref1, ref_snaps1);
        auto retry0 = fm::full_attention_rows(
            w, prefix, inputs.segment(0, rpl), mx::slice(positions, {0, 0}, {rpl, 3}),
            lane0, rotary, false, [&](int, const vf::AttentionCache&) {});
        auto retry1 = fm::full_attention_rows(
            w, prefix, inputs.segment(rpl, rpl), mx::slice(positions, {rpl, 0}, {2 * rpl, 3}),
            lane1, rotary, false, [&](int, const vf::AttentionCache&) {});
        CHECK(mismatches(retry0, exp0) == 0, "lane 0 post-exception retry output differs");
        CHECK(mismatches(retry1, exp1) == 0, "lane 1 post-exception retry output differs");
        check_attention(lane0, ref0);
        check_attention(lane1, ref1);
        ++cases;
    }

    // Exception safety inside rows_stage: first after_row callback on contiguous lane 0 throws.
    {
        constexpr int width = 2;
        constexpr int rpl = 4;
        const std::vector<int> pasts{2051, 2059};
        vf::AttentionCache ref0 = make_lane_cache(pasts[0], seed, false);
        vf::AttentionCache ref1 = make_lane_cache(pasts[1], seed + 10, false);
        vf::AttentionCache lane0 = make_lane_cache(pasts[0], seed, false);
        vf::AttentionCache lane1 = make_lane_cache(pasts[1], seed + 10, false);
        seed += 100;
        auto [inputs, positions] = make_inputs(width * rpl, 16, pasts, rpl, seed);
        seed += 10;

        const auto mark0 = vf::transaction::capture(lane0);
        const auto mark1 = vf::transaction::capture(lane1);
        std::array<vf::AttentionCache*, width> ptrs{&lane0, &lane1};
        bool threw = false;
        bool fail_first = true;
        try {
            (void)fm::full_attention_rows_lanes(
                w, prefix, inputs, positions, ptrs, rpl, rotary, false,
                [&](int lane, int, const vf::AttentionCache&) {
                    if (lane == 0 && fail_first) {
                        fail_first = false;
                        throw std::runtime_error("injected after_row error");
                    }
                });
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw, "after_row callback failure must propagate");
        CHECK(lane0.keys.has_value() && lane0.values.has_value(),
              "contiguous lane 0 K/V handle vanished after rows_stage unwind");
        vf::transaction::restore(lane0, mark0);
        vf::transaction::restore(lane1, mark1);

        std::vector<vf::AttentionCache> ref_snaps0, ref_snaps1;
        auto exp0 = run_per_row_reference(inputs, positions, 0, rpl, ref0, ref_snaps0);
        auto exp1 = run_per_row_reference(inputs, positions, rpl, rpl, ref1, ref_snaps1);
        auto retry = fm::full_attention_rows_lanes(
            w, prefix, inputs, positions, ptrs, rpl, rotary, false,
            [&](int, int, const vf::AttentionCache&) {});
        CHECK(retry.has_value(), "post-after_row-unwind retry returned nullopt");
        if (!retry.has_value()) {
            return 1;
        }
        CHECK(mismatches(*retry, mx::concatenate({exp0, exp1}, 0)) == 0,
              "post-after_row-unwind retry output differs");
        check_attention(lane0, ref0);
        check_attention(lane1, ref1);
        ++cases;
    }

    // Mixed dense + sparse lanes must return nullopt without touching any cache.
    {
        const std::vector<int> pasts{fm::pair_dense_limit, fm::pair_dense_limit - 1};
        std::vector<vf::AttentionCache> caches{
            make_lane_cache(pasts[0], 9801, false),
            make_lane_cache(pasts[1], 9811, false),
        };
        const auto snap0 = caches[0];
        const auto snap1 = caches[1];
        auto [inputs, positions] = make_inputs(8, 16, pasts, 4, 9820);
        std::array<vf::AttentionCache*, 2> ptrs{&caches[0], &caches[1]};
        const uint64_t before_wide = fm::wide_lane_layers[2];
        int cb_calls = 0;
        auto got = fm::full_attention_rows_lanes(
            w, prefix, inputs, positions, ptrs, 4, rotary, false,
            [&](int, int, const vf::AttentionCache&) { ++cb_calls; });
        CHECK(!got.has_value(), "mixed dense/sparse lanes must return nullopt");
        CHECK(cb_calls == 0, "mixed dense/sparse lanes must not invoke after_row");
        CHECK(fm::wide_lane_layers[2] == before_wide, "mixed dense/sparse lanes must not increment wide_lane_layers");
        check_attention(caches[0], snap0);
        check_attention(caches[1], snap1);
        ++cases;
    }

    // Fallbacks: VESPERFORGE_FLASH_BATCH_QSA_GATE=0 and VESPERFORGE_QSA_FUSED_KEYS=0 must stay 0-ULP.
    for (const char* env_name : {"VESPERFORGE_FLASH_BATCH_QSA_GATE", "VESPERFORGE_QSA_FUSED_KEYS"}) {
        for (const auto [width, rpl] : std::array<std::pair<int, int>, 3>{{{2, 4}, {4, 6}, {2, 8}}}) {
            std::vector<int> pasts(width);
            std::vector<vf::AttentionCache> ref_caches, batch_caches;
            for (int n = 0; n < width; ++n) {
                pasts[n] = 2051 + n * 9 + (n % 2) * 13;
                ref_caches.push_back(make_lane_cache(pasts[n], seed + n * 10, false));
                batch_caches.push_back(make_lane_cache(pasts[n], seed + n * 10, false));
            }
            seed += 100;
            auto [inputs, positions] = make_inputs(width * rpl, 16, pasts, rpl, seed);
            seed += 10;

            std::vector<Array> ref_outs;
            std::vector<std::vector<vf::AttentionCache>> ref_snaps(width);
            for (int n = 0; n < width; ++n) {
                ref_outs.push_back(run_per_row_reference(
                    inputs, positions, n * rpl, rpl, ref_caches[n], ref_snaps[n]));
            }
            auto expected = mx::concatenate(std::move(ref_outs), 0);

            ScopedEnv off(env_name, "0");
            std::vector<vf::AttentionCache*> ptrs(width);
            for (int n = 0; n < width; ++n) ptrs[n] = &batch_caches[n];
            std::vector<std::vector<vf::AttentionCache>> batch_snaps(width);
            for (int n = 0; n < width; ++n) batch_snaps[n].resize(rpl - 1);
            const uint64_t before_wide = fm::wide_lane_layers[width];
            auto actual = fm::full_attention_rows_lanes(
                w, prefix, inputs, positions, ptrs, rpl, rotary, false,
                [&](int lane, int r, const vf::AttentionCache& c) { batch_snaps[lane][r] = c; });
            CHECK(actual.has_value(), "%s=0 fallback returned nullopt (W=%d rpl=%d)", env_name, width, rpl);
            if (!actual.has_value()) {
                return 1;
            }
            CHECK(fm::wide_lane_layers[width] == before_wide + 1,
                  "%s=0 fallback did not increment wide_lane_layers[%d]", env_name, width);
            CHECK(mismatches(*actual, expected) == 0,
                  "%s=0 fallback output differs (W=%d rpl=%d)", env_name, width, rpl);
            for (int n = 0; n < width; ++n) {
                check_attention(batch_caches[n], ref_caches[n]);
                for (int r = 0; r < rpl - 1; ++r) {
                    check_attention(batch_snaps[n][r], ref_snaps[n][r]);
                }
            }
            ++cases;
        }
    }

    // FP32 fallback boundary: W=2, rpl=8 across block boundaries where first pair_max_blocks < full_bank_blocks.
    {
        constexpr int width = 2;
        constexpr int rpl = 8;
        const std::vector<int> pasts{16385, 16387};
        std::vector<vf::AttentionCache> ref_caches, batch_caches;
        for (int n = 0; n < width; ++n) {
            ref_caches.push_back(make_lane_cache(pasts[n], seed + n * 10, false));
            batch_caches.push_back(make_lane_cache(pasts[n], seed + n * 10, false));
        }
        seed += 100;
        auto [inputs, positions] = make_inputs(width * rpl, 16, pasts, rpl, seed);
        seed += 10;

        std::vector<Array> ref_outs;
        std::vector<std::vector<vf::AttentionCache>> ref_snaps(width);
        for (int n = 0; n < width; ++n) {
            ref_outs.push_back(run_per_row_reference(
                inputs, positions, n * rpl, rpl, ref_caches[n], ref_snaps[n]));
        }
        auto expected = mx::concatenate(std::move(ref_outs), 0);

        ScopedEnv off("VESPERFORGE_QSA_FUSED_KEYS", "0");
        std::array<vf::AttentionCache*, width> ptrs{&batch_caches[0], &batch_caches[1]};
        std::vector<std::vector<vf::AttentionCache>> batch_snaps(width);
        for (int n = 0; n < width; ++n) batch_snaps[n].resize(rpl - 1);
        const uint64_t before_wide = fm::wide_lane_layers[width];
        auto actual = fm::full_attention_rows_lanes(
            w, prefix, inputs, positions, ptrs, rpl, rotary, false,
            [&](int lane, int r, const vf::AttentionCache& c) { batch_snaps[lane][r] = c; });
        CHECK(actual.has_value(), "FP32 boundary W=2 rpl=8 returned nullopt");
        if (!actual.has_value()) {
            return 1;
        }
        CHECK(fm::wide_lane_layers[width] == before_wide + 1,
              "FP32 boundary W=2 rpl=8 did not increment wide_lane_layers[2]");
        CHECK(mismatches(*actual, expected) == 0,
              "FP32 boundary W=2 rpl=8 output differs");
        for (int n = 0; n < width; ++n) {
            check_attention(batch_caches[n], ref_caches[n]);
            for (int r = 0; r < rpl - 1; ++r) {
                check_attention(batch_snaps[n][r], ref_snaps[n][r]);
            }
        }
        ++cases;
    }

    std::printf("   %d multi-lane wide QSA comparisons at 0 ULP\n", cases);
    return 0;
}

int run_wide_qsa(const Geo& g) {
    using namespace vf::attention_detail;
    using vf::flash_mtp::RowQueries;
    using vf::flash_mtp::RowStage;
    mx::set_cache_limit(size_t{512} << 20);
    int cases = 0;
    for (const int rows : {2, 4, 6, 8, 10, 12, 16}) {
        const std::vector<int> pasts = rows <= 8
            ? std::vector<int>{2046, 2047, 2048, 2049, 2050, 2051, 2052, 8192}
            : std::vector<int>{2051, 8192};
        for (const int past : pasts) {
            for (const bool mirror : {false, true}) {
                const int end = past + rows;
                const auto kv = [&](uint64_t seed) {
                    return mx::slice(normal({kv_heads, end + 64, full_head_dim}, seed, 1.0f),
                                     {0, 0, 0}, {kv_heads, end, full_head_dim});
                };
                RowStage stage{vf::AttentionCache{}, {}, kv(210), kv(211),
                               normal({rows, g.q_heads, full_head_dim}, 212, 0.5f),
                               rows, past, g.q_heads, {}, std::nullopt};
                stage.updated.index_bank_rows = end / block_size;
                stage.updated.index_keys = mirror
                    ? mx::zeros({end / block_size, index_head_dim}, mx::bfloat16)
                    : normal({end / block_size, index_head_dim}, 213, 1.0f);
                stage.score_bank = mirror ? mx::astype(*stage.updated.index_keys, mx::float32)
                                          : *stage.updated.index_keys;
                for (int r = 0; r < rows; ++r) {
                    stage.blocks[r] = (past + r + 1) / block_size;
                    stage.prepared[r] = RowQueries{
                        normal({1, g.q_heads, full_head_dim}, 214 + r, 1.0f), Array(0.0f),
                        normal({1, index_heads, index_head_dim}, 225 + r, 1.0f),
                    };
                }
                auto stock = stage;
                vf::AttentionCache stock_cache, wide_cache;
                setenv("VESPERFORGE_QSA_WIDE_ROWS", "0", 1);
                auto expected = vf::flash_mtp::rows_finish(stock, stock_cache);
                const auto before_attention = vf::flash_batch_qsa::attention_calls[1];
                const auto before_pairs = vf::qsa_singleton::pair_rows;
                setenv("VESPERFORGE_QSA_WIDE_ROWS", "1", 1);
                auto actual = vf::flash_mtp::rows_finish(stage, wide_cache);
                CHECK(mismatches(actual, expected) == 0, "QSA at %d past, %d rows, FP32 %d differs",
                      past, rows, mirror);
                if (past == 8192 && rows >= 4 && vf::qsa_indexed_decode::matches_stock_plan()) {
                    CHECK(vf::flash_batch_qsa::attention_calls[1] == before_attention + 1,
                          "packed attention did not run for %d rows, FP32 %d", rows, mirror);
                    if (!mirror && vf::qsa_block_keys::wide_scores_available(*stage.score_bank)) {
                        CHECK(vf::qsa_singleton::pair_rows == before_pairs,
                              "expected merged wide selection without pair fallback for %d rows", rows);
                    }
                }
                ++cases;
            }
        }
    }
    unsetenv("VESPERFORGE_QSA_WIDE_ROWS");
    std::printf("   %d QSA comparisons at 0 ULP (%s scorer)\n", cases,
                vf::qsa_block_keys::current_variant() == vf::qsa_block_keys::Variant::nax ? "NAX" : "SIMD");
    run_wide_qsa_lanes();
    return 0;
}

struct ScopedSinglePassGroupEnv {
    std::string saved;
    bool had = false;
    explicit ScopedSinglePassGroupEnv(const char* value) {
        if (const char* prev = std::getenv("VESPERFORGE_FLASH_BATCH_QSA_SINGLE_PASS_GROUP")) {
            had = true;
            saved = prev;
        }
        if (value) {
            setenv("VESPERFORGE_FLASH_BATCH_QSA_SINGLE_PASS_GROUP", value, 1);
        } else {
            unsetenv("VESPERFORGE_FLASH_BATCH_QSA_SINGLE_PASS_GROUP");
        }
    }
    ~ScopedSinglePassGroupEnv() {
        if (had) {
            setenv("VESPERFORGE_FLASH_BATCH_QSA_SINGLE_PASS_GROUP", saved.c_str(), 1);
        } else {
            unsetenv("VESPERFORGE_FLASH_BATCH_QSA_SINGLE_PASS_GROUP");
        }
    }
};

struct ScopedTwoPassFastEnv {
    std::string saved;
    bool had = false;
    explicit ScopedTwoPassFastEnv(const char* value) {
        if (const char* prev = std::getenv("VESPERFORGE_FLASH_BATCH_QSA_2PASS_FAST")) {
            had = true;
            saved = prev;
        }
        if (value) {
            setenv("VESPERFORGE_FLASH_BATCH_QSA_2PASS_FAST", value, 1);
        } else {
            unsetenv("VESPERFORGE_FLASH_BATCH_QSA_2PASS_FAST");
        }
    }
    ~ScopedTwoPassFastEnv() {
        if (had) {
            setenv("VESPERFORGE_FLASH_BATCH_QSA_2PASS_FAST", saved.c_str(), 1);
        } else {
            unsetenv("VESPERFORGE_FLASH_BATCH_QSA_2PASS_FAST");
        }
    }
};

Array unaligned_bf16_slice(const mx::Shape& shape, int elem_shift, uint64_t seed) {
    int total = 1;
    for (int d : shape) {
        total *= d;
    }
    auto flat = normal({total + elem_shift}, seed, 1.0f);
    mx::eval(flat);
    auto sliced = mx::reshape(mx::slice(flat, {elem_shift}, {elem_shift + total}), shape);
    mx::eval(sliced);
    return sliced;
}

void check_flash_batch_qsa_single_pass() {
    namespace fb = vf::flash_batch_qsa;
    namespace qid = vf::qsa_indexed_decode;
    auto run_pair = [](std::span<const Array> q, std::span<const Array> k, std::span<const Array> v,
                       std::span<const Array> idx, int rpl, const Array* packed = nullptr,
                       const Array* q_packed = nullptr) {
        Array grouped_out(0), fallback_out(0);
        {
            ScopedSinglePassGroupEnv env(nullptr);
            CHECK(fb::single_pass_grouped_enabled(), "grouped single pass should be enabled by default");
            grouped_out = fb::launch_single_pass(q, k, v, idx, rpl, packed, q_packed);
            mx::eval(grouped_out);
        }
        {
            ScopedSinglePassGroupEnv env("1");
            CHECK(!fb::single_pass_grouped_enabled(), "ENV=1 must disable grouped single pass");
            fallback_out = fb::launch_single_pass(q, k, v, idx, rpl, packed, q_packed);
            mx::eval(fallback_out);
        }
        CHECK(qid::same_bits(grouped_out, fallback_out),
              "grouped single pass differs from ENV=1 fallback (rows=%zu, heads=%d, rpl=%d)",
              q.size(), q[0].shape(1), rpl);
        for (size_t r = 0; r < q.size(); ++r) {
            const size_t cache = r / static_cast<size_t>(rpl);
            auto row_out = mx::contiguous(mx::slice(grouped_out, {static_cast<int>(r), 0, 0},
                                                    {static_cast<int>(r) + 1, q[0].shape(1), 256}));
            auto one_lane = qid::launch_single_pass(q[r], k[cache], v[cache], idx[r]);
            mx::eval(row_out, one_lane);
            CHECK(qid::same_bits(row_out, one_lane),
                  "grouped single pass row %zu differs from one-lane single pass (heads=%d, rpl=%d)",
                  r, q[0].shape(1), rpl);
            if (qid::stock_single_pass() && qid::supports(q[r], k[cache], v[cache], idx[r])) {
                auto stock = qid::stock_attention(q[r], k[cache], v[cache], idx[r]);
                mx::eval(stock);
                CHECK(qid::same_bits(row_out, stock),
                      "grouped single pass row %zu differs from stock attention (heads=%d, rpl=%d)",
                      r, q[0].shape(1), rpl);
            }
        }
        return grouped_out;
    };

    // 1. rpl in {1, 2, 4, 6, 8} x GQA in {3, 5, 8, 12} (divisible and non-divisible).
    for (const int gqa : {3, 5, 8, 12}) {
        const int heads = qid::kv_heads * gqa;
        for (const auto& [kv_lanes, rpl] :
             std::array<std::pair<int, int>, 5>{{{2, 1}, {2, 2}, {1, 4}, {1, 6}, {1, 8}}}) {
            const int rows = kv_lanes * rpl;
            constexpr int keys = 4200;
            std::vector<Array> q, k, v, idx, pad;
            for (int lane = 0; lane < kv_lanes; ++lane) {
                auto kc = normal({2, keys + 32, 256}, 1100 + gqa * 17 + lane, 1.0f);
                auto vc = normal({2, keys + 32, 256}, 1200 + gqa * 17 + lane, 1.0f);
                k.push_back(mx::slice(kc, {0, 0, 0}, {2, keys, 256}));
                v.push_back(mx::slice(vc, {0, 0, 0}, {2, keys, 256}));
            }
            for (int r = 0; r < rows; ++r) {
                const int count = 2048 + (r % 4);
                q.push_back(normal({1, heads, 256}, 1300 + gqa * 31 + rpl * 11 + r, 1.0f));
                auto ids = mx::reshape(mx::arange(r, r + 2 * count, 2, mx::int32), {1, count});
                idx.push_back(ids);
                pad.push_back(count == fb::token_slots
                    ? ids
                    : mx::concatenate({ids, mx::full({1, fb::token_slots - count}, -1, mx::int32)}, 1));
            }
            auto packed = mx::contiguous(mx::concatenate(pad, 0));
            mx::eval(packed);
            (void)run_pair(q, k, v, idx, rpl, nullptr, nullptr);
            (void)run_pair(q, k, v, idx, rpl, &packed, nullptr);
        }
    }

    // 2. +2B and +4B row-contiguous non-16B-aligned slices across q_packed, k, and v.
    for (const int elem_shift : {1, 2}) {
        const int64_t expected_offset = static_cast<int64_t>(elem_shift) * 2;
        for (const int heads : {10, 24}) {
            constexpr int kv_lanes = 2, rpl = 2, rows = kv_lanes * rpl, keys = 2100;
            auto q_packed = unaligned_bf16_slice({rows, heads, 256}, elem_shift, 1500 + heads);
            CHECK(q_packed.flags().row_contiguous && q_packed.offset() == expected_offset,
                  "q_packed unaligned invariant failed shift=%d off=%lld",
                  elem_shift, static_cast<long long>(q_packed.offset()));
            std::vector<Array> q, k, v, idx;
            for (int lane = 0; lane < kv_lanes; ++lane) {
                auto ku = unaligned_bf16_slice({2, keys, 256}, elem_shift, 1600 + heads + lane);
                auto vu = unaligned_bf16_slice({2, keys, 256}, elem_shift, 1700 + heads + lane);
                CHECK(ku.flags().row_contiguous && ku.offset() == expected_offset &&
                      vu.flags().row_contiguous && vu.offset() == expected_offset,
                      "k/v unaligned invariant failed shift=%d off=%lld/%lld",
                      elem_shift, static_cast<long long>(ku.offset()), static_cast<long long>(vu.offset()));
                k.push_back(std::move(ku));
                v.push_back(std::move(vu));
            }
            for (int r = 0; r < rows; ++r) {
                const int count = 2048 + (r % 4);
                q.push_back(mx::contiguous(mx::slice(q_packed, {r, 0, 0}, {r + 1, heads, 256})));
                idx.push_back(mx::reshape(mx::arange(0, count, 1, mx::int32), {1, count}));
            }
            (void)run_pair(q, k, v, idx, rpl, nullptr, &q_packed);
        }
    }

    // 3. qNaN / +/-Inf / -0.0 / subnormal rows and sibling head isolation.
    {
        constexpr int kv_lanes = 2, rpl = 2, rows = kv_lanes * rpl, heads = 24, kv_rows = 64;
        std::vector<Array> q, k, v, idx;
        for (int lane = 0; lane < kv_lanes; ++lane) {
            std::vector<uint16_t> k_bits(2 * kv_rows * 256, 0x3b80u);
            std::vector<uint16_t> v_bits(2 * kv_rows * 256, 0x3b80u);
            auto set_row = [](std::vector<uint16_t>& buf, int kv, int row, uint16_t val) {
                for (int d = 0; d < 256; ++d) {
                    buf[(kv * kv_rows + row) * 256 + d] = val;
                }
            };
            // Poison unselected rows with qNaN and +/-Inf.
            set_row(k_bits, 0, 0, 0x7fc0u);
            set_row(v_bits, 0, 0, 0x7fc0u);
            set_row(k_bits, 1, 1, 0x7f80u);
            set_row(v_bits, 1, 1, 0xff80u);
            // Put -0.0 and BF16 subnormals on selected rows.
            set_row(k_bits, 0, 2, 0x8000u);
            set_row(v_bits, 0, 2, 0x8000u);
            set_row(k_bits, 0, 3, 0x0001u);
            set_row(v_bits, 0, 3, 0x0001u);
            set_row(k_bits, 1, 3, 0x8001u);
            set_row(v_bits, 1, 3, 0x0002u);
            auto k_sp = mx::view(Array(k_bits.data(), {2, kv_rows, 256}, mx::uint16), mx::bfloat16);
            auto v_sp = mx::view(Array(v_bits.data(), {2, kv_rows, 256}, mx::uint16), mx::bfloat16);
            mx::eval(k_sp, v_sp);
            k.push_back(std::move(k_sp));
            v.push_back(std::move(v_sp));
        }
        std::vector<int32_t> sel;
        for (int r = 2; r < 35; ++r) {
            sel.push_back(r);
        }
        for (int r = 0; r < rows; ++r) {
            std::vector<uint16_t> q_bits(heads * 256, 0x3c00u);
            if (r == 0) {
                // Poison head 0 (qNaN), head 2 (+Inf), head 12 (-Inf); keep sibling heads 1, 3, 13, 23 finite.
                for (int d = 0; d < 256; ++d) {
                    q_bits[0 * 256 + d] = 0x7fc0u;
                    q_bits[2 * 256 + d] = 0x7f80u;
                    q_bits[12 * 256 + d] = 0xff80u;
                    q_bits[1 * 256 + d] = (d & 1) ? 0x8000u : 0x0001u;
                }
            }
            auto q_sp = mx::view(Array(q_bits.data(), {1, heads, 256}, mx::uint16), mx::bfloat16);
            auto ids_sp = Array(sel.data(), {1, static_cast<int>(sel.size())}, mx::int32);
            mx::eval(q_sp, ids_sp);
            q.push_back(std::move(q_sp));
            idx.push_back(std::move(ids_sp));
        }
        auto out = mx::astype(run_pair(q, k, v, idx, rpl), mx::float32);
        mx::eval(out);
        const float* ptr = out.data<float>();
        for (int finite_head : {1, 3, 13, 23}) {
            for (int d = 0; d < 256; ++d) {
                CHECK(std::isfinite(ptr[finite_head * 256 + d]),
                      "sibling head %d polluted at d=%d", finite_head, d);
            }
        }
        for (int r = 1; r < rows; ++r) {
            for (int h = 0; h < heads; ++h) {
                for (int d = 0; d < 256; ++d) {
                    CHECK(std::isfinite(ptr[(r * heads + h) * 256 + d]),
                          "sibling row %d head %d polluted at d=%d", r, h, d);
                }
            }
        }
    }

    // 4. Prewarm hits without polluting call counters.
    {
        const auto saved_select = fb::select_calls;
        const auto saved_attn = fb::attention_calls;
        const auto saved_gate = fb::gate_calls;
        fb::prewarm(true, 16);
        fb::prewarm(true, 24);
        CHECK(fb::select_calls == saved_select && fb::attention_calls == saved_attn &&
              fb::gate_calls == saved_gate,
              "flash_batch_qsa::prewarm polluted call counters");
        CHECK(fb::launches(16) && fb::launches(24), "flash_batch_qsa::launches failed after prewarm");
    }
    std::printf("   grouped single-pass attention: rpl 1/2/4/6/8, GQA 3/5/8/12, +2B/+4B, special values, prewarm PASS\n");
}

void check_flash_batch_qsa_two_pass() {
    namespace fb = vf::flash_batch_qsa;
    namespace qid = vf::qsa_indexed_decode;
    {
        ScopedTwoPassFastEnv env_default(nullptr);
        CHECK(fb::two_pass_fast_enabled(), "two-pass fast path should be enabled by default");
        ScopedTwoPassFastEnv env_on("1");
        CHECK(fb::two_pass_fast_enabled(), "VESPERFORGE_FLASH_BATCH_QSA_2PASS_FAST=1 must enable fast path");
        ScopedTwoPassFastEnv env_off("0");
        CHECK(!fb::two_pass_fast_enabled(), "VESPERFORGE_FLASH_BATCH_QSA_2PASS_FAST=0 must disable fast path");
    }

    bool checked_fast_pso = false;
    auto inspect_built = [&](const std::vector<std::string>& built, bool require_fast_only) {
        for (const auto& name : built) {
            CHECK(name.find("_2_fast") == std::string::npos,
                  "unexpected _2_fast PSO compiled: %s",
                  name.c_str());
            const auto pos = name.find("vf_flash_batch_qsa_indexed_");
            if (pos == std::string::npos) {
                continue;
            }
            const std::string_view suffix = std::string_view(name).substr(pos);
            const bool is_shared_p1 =
                suffix.starts_with("vf_flash_batch_qsa_indexed_1_shared");
            const bool is_vendored_p2 =
                suffix == "vf_flash_batch_qsa_indexed_2" ||
                suffix.starts_with("vf_flash_batch_qsa_indexed_2_BLOCKS_") ||
                suffix.starts_with("vf_flash_batch_qsa_indexed_2_D_") ||
                suffix.starts_with("vf_flash_batch_qsa_indexed_2_T_");
            if (require_fast_only) {
                CHECK(is_shared_p1 || is_vendored_p2,
                      "unexpected batched two-pass PSO compiled under FAST=1: %s",
                      name.c_str());
            }
            if (is_shared_p1) {
                checked_fast_pso = true;
            }
        }
    };

    pipeline_counter::install();
    inspect_built(pipeline_counter::take(), false);

    auto run_pair = [&](std::span<const Array> q, std::span<const Array> k, std::span<const Array> v,
                        std::span<const Array> idx, int rpl, const Array* packed = nullptr,
                        const Array* q_packed = nullptr) {
        Array fast_out(0), ref_out(0);
        {
            ScopedTwoPassFastEnv env("1");
            CHECK(fb::two_pass_fast_enabled(), "FAST=1 must enable shared two-pass path");
            inspect_built(pipeline_counter::take(), false);
            fast_out = fb::launch_two_pass(q, k, v, idx, rpl, packed, q_packed);
            mx::eval(fast_out);
            inspect_built(pipeline_counter::take(), true);
        }
        {
            ScopedTwoPassFastEnv env("0");
            CHECK(!fb::two_pass_fast_enabled(), "FAST=0 must select vendored two-pass fallback");
            ref_out = fb::launch_two_pass(q, k, v, idx, rpl, packed, q_packed);
            mx::eval(ref_out);
            inspect_built(pipeline_counter::take(), false);
        }
        CHECK(qid::same_bits(fast_out, ref_out),
              "two-pass fast path differs from FAST=0 fallback (rows=%zu, heads=%d, rpl=%d)",
              q.size(), q[0].shape(1), rpl);
        return fast_out;
    };

    // 1. heads in {16 (GQA=8), 24 (GQA=12)} x (kv_lanes, rpl) covering multi-lane {1,2,4}x{1,2}
    //    and single-stream CopyHistory {1}x{4,6,8} with ragged counts in {2048..2051}.
    constexpr std::pair<int, int> geometries[] = {
        {1, 1}, {1, 2}, {1, 4}, {1, 6}, {1, 8},
        {2, 1}, {2, 2}, {4, 1}, {4, 2},
    };
    for (const int heads : {16, 24}) {
        for (const auto [kv_lanes, rpl] : geometries) {
            const int rows = kv_lanes * rpl;
            std::vector<Array> q, k, v, idx, pad;
            std::vector<int> cache_lens;
            for (int lane = 0; lane < kv_lanes; ++lane) {
                const int keys = 3000 + 517 * lane;
                cache_lens.push_back(keys);
                auto kc = normal({2, keys + 64, 256}, 2100 + heads * 13 + kv_lanes * 7 + lane, 1.0f);
                auto vc = normal({2, keys + 64, 256}, 2200 + heads * 13 + kv_lanes * 7 + lane, 1.0f);
                k.push_back(mx::slice(kc, {0, 0, 0}, {2, keys, 256}));
                v.push_back(mx::slice(vc, {0, 0, 0}, {2, keys, 256}));
            }
            for (int r = 0; r < rows; ++r) {
                const int count = 2048 + ((r + kv_lanes + rpl) % 4);
                const int keys = cache_lens[r / rpl];
                q.push_back(normal({1, heads, 256}, 2300 + heads * 19 + rpl * 11 + r, 1.0f));
                auto ids = mx::sort(mx::slice(
                    mx::random::permutation(keys, mx::random::key(2400 + heads * 17 + r)), {0}, {count}));
                auto row_ids = mx::reshape(mx::astype(ids, mx::int32), {1, count});
                idx.push_back(row_ids);
                pad.push_back(count == fb::token_slots
                    ? row_ids
                    : mx::concatenate({row_ids, mx::full({1, fb::token_slots - count}, -7, mx::int32)}, 1));
            }
            auto packed = mx::contiguous(mx::concatenate(pad, 0));
            auto q_packed = mx::contiguous(mx::concatenate(q, 0));
            mx::eval(packed, q_packed);
            (void)run_pair(q, k, v, idx, rpl, nullptr, nullptr);
            (void)run_pair(q, k, v, idx, rpl, &packed, &q_packed);
            if (kv_lanes == 1 && (rpl == 4 || rpl == 6 || rpl == 8)) {
                Array attn_fast(0), attn_ref(0);
                {
                    ScopedTwoPassFastEnv env("1");
                    auto out = fb::attention_contiguous(q, k, v, idx, rpl, &packed, &q_packed);
                    CHECK(out.has_value(),
                          "attention_contiguous declined CopyHistory kv_lanes=1 rpl=%d heads=%d under FAST=1",
                          rpl, heads);
                    if (out) {
                        attn_fast = *out;
                        mx::eval(attn_fast);
                    }
                }
                {
                    ScopedTwoPassFastEnv env("0");
                    auto out = fb::attention_contiguous(q, k, v, idx, rpl, &packed, &q_packed);
                    CHECK(out.has_value(),
                          "attention_contiguous declined CopyHistory kv_lanes=1 rpl=%d heads=%d under FAST=0",
                          rpl, heads);
                    if (out) {
                        attn_ref = *out;
                        mx::eval(attn_ref);
                    }
                }
                CHECK(qid::same_bits(attn_fast, attn_ref),
                      "attention_contiguous CopyHistory FAST=1 differs from FAST=0 (rpl=%d, heads=%d)",
                      rpl, heads);
            }
        }
    }
    CHECK(checked_fast_pso, "expected shared two-pass Pass 1 PSO compilation under FAST=1");

    // 2. +2B and +4B non-16B-aligned slices across q_packed, k, and v for heads in {16, 24}.
    for (const int elem_shift : {1, 2}) {
        const int64_t expected_offset = static_cast<int64_t>(elem_shift) * 2;
        for (const int heads : {16, 24}) {
            constexpr int kv_lanes = 2, rpl = 2, rows = kv_lanes * rpl, keys = 2200;
            auto q_packed = unaligned_bf16_slice({rows, heads, 256}, elem_shift, 2500 + heads + elem_shift);
            CHECK(q_packed.flags().row_contiguous && q_packed.offset() == expected_offset,
                  "two-pass q_packed +%dB offset invariant failed off=%lld",
                  elem_shift * 2, static_cast<long long>(q_packed.offset()));
            std::vector<Array> q, k, v, idx;
            for (int lane = 0; lane < kv_lanes; ++lane) {
                auto ku = unaligned_bf16_slice({2, keys + 17 * lane, 256}, elem_shift, 2600 + heads + lane);
                auto vu = unaligned_bf16_slice({2, keys + 17 * lane, 256}, elem_shift, 2700 + heads + lane);
                CHECK(ku.flags().row_contiguous && ku.offset() == expected_offset &&
                      vu.flags().row_contiguous && vu.offset() == expected_offset,
                      "two-pass k/v +%dB offset invariant failed off=%lld/%lld",
                      elem_shift * 2, static_cast<long long>(ku.offset()),
                      static_cast<long long>(vu.offset()));
                k.push_back(std::move(ku));
                v.push_back(std::move(vu));
            }
            for (int r = 0; r < rows; ++r) {
                const int count = 2048 + (r % 4);
                q.push_back(mx::contiguous(mx::slice(q_packed, {r, 0, 0}, {r + 1, heads, 256})));
                idx.push_back(mx::reshape(mx::arange(r, r + count, 1, mx::int32), {1, count}));
            }
            (void)run_pair(q, k, v, idx, rpl, nullptr, &q_packed);
        }
    }

    // 3. NaN / +/-Inf poisoned unselected KV rows with ragged counts in {2048..2051}.
    for (const int heads : {16, 24}) {
        constexpr int kv_lanes = 2, rpl = 2, rows = kv_lanes * rpl, kv_rows = 2120;
        std::vector<Array> q, k, v, idx;
        for (int lane = 0; lane < kv_lanes; ++lane) {
            std::vector<uint16_t> k_bits(2 * kv_rows * 256, 0x7fc0u);
            std::vector<uint16_t> v_bits(2 * kv_rows * 256, 0x7fc0u);
            auto set_row = [](std::vector<uint16_t>& buf, int kv, int row, uint16_t val) {
                for (int d = 0; d < 256; ++d) {
                    buf[(kv * kv_rows + row) * 256 + d] = val;
                }
            };
            // Populate selected rows [8, 8 + 2051) with finite values, -0.0, and subnormals;
            // keep unselected rows [0, 8) and [8 + 2051, kv_rows) poisoned with qNaN / +/-Inf.
            for (int row = 8; row < 8 + fb::token_slots; ++row) {
                const uint16_t kv0 = row == 8 ? 0x8000u : row == 9 ? 0x0001u
                    : static_cast<uint16_t>(0x3b80u + ((row + lane * 13) & 0x3fu));
                const uint16_t kv1 = row == 8 ? 0x0002u : row == 9 ? 0x8001u
                    : static_cast<uint16_t>(0xbb80u + ((row * 3 + lane * 7) & 0x3fu));
                set_row(k_bits, 0, row, kv0);
                set_row(k_bits, 1, row, kv1);
                set_row(v_bits, 0, row, kv1);
                set_row(v_bits, 1, row, kv0);
            }
            set_row(k_bits, 0, 0, 0x7f80u);
            set_row(v_bits, 1, 1, 0xff80u);
            set_row(k_bits, 1, kv_rows - 1, 0x7fc0u);
            set_row(v_bits, 0, kv_rows - 1, 0x7fc0u);
            auto k_sp = mx::view(Array(k_bits.data(), {2, kv_rows, 256}, mx::uint16), mx::bfloat16);
            auto v_sp = mx::view(Array(v_bits.data(), {2, kv_rows, 256}, mx::uint16), mx::bfloat16);
            mx::eval(k_sp, v_sp);
            k.push_back(std::move(k_sp));
            v.push_back(std::move(v_sp));
        }
        for (int r = 0; r < rows; ++r) {
            const int count = 2048 + (r % 4);
            q.push_back(normal({1, heads, 256}, 2800 + heads * 7 + r, 0.5f));
            idx.push_back(mx::reshape(mx::arange(8, 8 + count, 1, mx::int32), {1, count}));
        }
        auto out = mx::astype(run_pair(q, k, v, idx, rpl), mx::float32);
        mx::eval(out);
        const float* ptr = out.data<float>();
        const int total = rows * heads * 256;
        for (int i = 0; i < total; ++i) {
            CHECK(std::isfinite(ptr[i]), "two-pass output polluted by NaN-poisoned unselected row at %d", i);
        }
    }

    // 4. 1M (1,000,000) 64-bit KV offset parity check.
    {
        constexpr int ctx_1m = 1000000;
        std::vector<Array> k_1m, v_1m;
        k_1m.push_back(mx::random::uniform(-1.0f, 1.0f, {2, ctx_1m, 256}, mx::bfloat16, mx::random::key(2901)));
        v_1m.push_back(mx::random::uniform(-1.0f, 1.0f, {2, ctx_1m, 256}, mx::bfloat16, mx::random::key(2902)));
        mx::eval(k_1m[0], v_1m[0]);
        for (const int heads : {16, 24}) {
            constexpr int rpl = 4;
            std::vector<Array> q_1m, idx_1m;
            for (int r = 0; r < rpl; ++r) {
                const int count = 2048 + (r % 4);
                q_1m.push_back(normal({1, heads, 256}, 2950 + heads * 7 + r, 1.0f));
                const int step = (ctx_1m - 16) / count;
                std::vector<int32_t> sel(count);
                for (int i = 0; i < count; ++i) {
                    sel[i] = i * step + ((r * 5 + i) % step);
                }
                std::sort(sel.begin(), sel.end());
                idx_1m.push_back(Array(sel.data(), {1, count}, mx::int32));
            }
            (void)run_pair(q_1m, k_1m, v_1m, idx_1m, rpl);
        }
        k_1m.clear();
        v_1m.clear();
        mx::synchronize();
        mx::clear_cache();
    }
    std::printf("   two-pass shared-KV attention: heads 16/24, W 1/2/4, rpl 1/2/4/6/8, +2B/+4B, 1M, NaN-poisoned unselected, vendored reduce PSO PASS\n");
}

int run_bench_qsa_2pass() {
    namespace fb = vf::flash_batch_qsa;
    namespace qid = vf::qsa_indexed_decode;
    mx::set_default_device(mx::Device::gpu);
    mx::set_cache_limit(size_t{256} << 20);
    constexpr int max_kv_lanes = 4;
    constexpr int abba_rounds = 8;
    constexpr int reps = 20;
    constexpr std::pair<int, int> lane_rpl_grid[] = {
        {1, 2}, {1, 4}, {1, 6}, {1, 8},
        {2, 1}, {2, 2}, {4, 1}, {4, 2},
    };
    std::printf("heads,W,rpl,context,a_median_ms,b_median_ms,a_mean_ms,b_mean_ms,speedup_x,delta_pct,peak_a_bytes,peak_b_bytes,delta_peak_bytes,zero_ulp\n");
    for (const int context : {131072, 204800, 262144, 1000000}) {
        std::vector<Array> k_all, v_all;
        k_all.reserve(max_kv_lanes);
        v_all.reserve(max_kv_lanes);
        for (int lane = 0; lane < max_kv_lanes; ++lane) {
            auto kl = mx::random::uniform(-1.0f, 1.0f, {qid::kv_heads, context, qid::head_dim},
                                          mx::bfloat16, mx::random::key(7000 + context / 1000 + lane * 2));
            auto vl = mx::random::uniform(-1.0f, 1.0f, {qid::kv_heads, context, qid::head_dim},
                                          mx::bfloat16, mx::random::key(7001 + context / 1000 + lane * 2));
            mx::eval(kl, vl);
            k_all.push_back(std::move(kl));
            v_all.push_back(std::move(vl));
        }
        mx::synchronize();
        for (const int heads : {16, 24}) {
            for (const auto [kv_lanes, rpl] : lane_rpl_grid) {
                const int rows = kv_lanes * rpl;
                const std::span<const Array> k(k_all.data(), static_cast<size_t>(kv_lanes));
                const std::span<const Array> v(v_all.data(), static_cast<size_t>(kv_lanes));
                std::vector<Array> q, idx, pad;
                for (int r = 0; r < rows; ++r) {
                    const int count = 2048 + (r % 4);
                    q.push_back(normal({1, heads, qid::head_dim}, 7500 + heads * 17 + rpl * 11 + r, 1.0f));
                    const int step = std::max(1, (context - 16) / count);
                    std::vector<int32_t> sel(count);
                    for (int i = 0; i < count; ++i) {
                        sel[i] = std::min(context - 1, i * step + ((r * 7 + i * 3) % std::max(1, step)));
                    }
                    std::sort(sel.begin(), sel.end());
                    auto row_ids = Array(sel.data(), {1, count}, mx::int32);
                    idx.push_back(row_ids);
                    pad.push_back(count == fb::token_slots
                        ? row_ids
                        : mx::concatenate({row_ids, mx::full({1, fb::token_slots - count}, -1, mx::int32)}, 1));
                }
                auto packed = mx::contiguous(mx::concatenate(pad, 0));
                auto q_packed = mx::contiguous(mx::concatenate(q, 0));
                mx::eval(packed, q_packed);
                mx::synchronize();

                // Warmup + 0-ULP + Peak memory delta (measure peak with identical live tensors).
                size_t peak_a = 0, peak_b = 0;
                int zero_ulp = 0;
                {
                    Array out_a(0), out_b(0);
                    {
                        ScopedTwoPassFastEnv env("0");
                        for (int w = 0; w < 3; ++w) {
                            out_a = fb::launch_two_pass(q, k, v, idx, rpl, &packed, &q_packed);
                            mx::eval(out_a);
                        }
                    }
                    {
                        ScopedTwoPassFastEnv env("1");
                        for (int w = 0; w < 3; ++w) {
                            out_b = fb::launch_two_pass(q, k, v, idx, rpl, &packed, &q_packed);
                            mx::eval(out_b);
                        }
                    }
                    zero_ulp = qid::same_bits(out_a, out_b) ? 1 : 0;
                    CHECK(zero_ulp == 1, "bench-qsa-2pass 0-ULP mismatch heads=%d W=%d rpl=%d ctx=%d",
                          heads, kv_lanes, rpl, context);
                }
                mx::synchronize();
                {
                    ScopedTwoPassFastEnv env("0");
                    mx::reset_peak_memory();
                    auto y = fb::launch_two_pass(q, k, v, idx, rpl, &packed, &q_packed);
                    mx::eval(y);
                    mx::synchronize();
                    peak_a = mx::get_peak_memory();
                }
                mx::synchronize();
                {
                    ScopedTwoPassFastEnv env("1");
                    mx::reset_peak_memory();
                    auto y = fb::launch_two_pass(q, k, v, idx, rpl, &packed, &q_packed);
                    mx::eval(y);
                    mx::synchronize();
                    peak_b = mx::get_peak_memory();
                }
                const int64_t delta_peak = static_cast<int64_t>(peak_b) - static_cast<int64_t>(peak_a);

                auto measure_leg = [&](const char* flag) {
                    ScopedTwoPassFastEnv env(flag);
                    mx::synchronize();
                    const auto t0 = Clock::now();
                    for (int i = 0; i < reps; ++i) {
                        auto y = fb::launch_two_pass(q, k, v, idx, rpl, &packed, &q_packed);
                        mx::eval(y);
                    }
                    mx::synchronize();
                    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / reps;
                };

                std::vector<double> samples_a, samples_b;
                samples_a.reserve(abba_rounds * 2);
                samples_b.reserve(abba_rounds * 2);
                for (int round = 0; round < abba_rounds; ++round) {
                    samples_a.push_back(measure_leg("0"));
                    samples_b.push_back(measure_leg("1"));
                    samples_b.push_back(measure_leg("1"));
                    samples_a.push_back(measure_leg("0"));
                }
                auto median = [](std::vector<double> xs) {
                    std::sort(xs.begin(), xs.end());
                    const size_t n = xs.size();
                    return (n & 1) ? xs[n / 2] : 0.5 * (xs[n / 2 - 1] + xs[n / 2]);
                };
                auto mean = [](const std::vector<double>& xs) {
                    return std::accumulate(xs.begin(), xs.end(), 0.0) / static_cast<double>(xs.size());
                };
                const double a_med = median(samples_a);
                const double b_med = median(samples_b);
                const double a_mean = mean(samples_a);
                const double b_mean = mean(samples_b);
                const double speedup = a_med / b_med;
                const double delta_pct = (b_med - a_med) / a_med * 100.0;
                std::printf("%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.3f,%.2f,%zu,%zu,%" PRId64 ",%d\n",
                            heads, kv_lanes, rpl, context, a_med, b_med, a_mean, b_mean,
                            speedup, delta_pct, peak_a, peak_b, delta_peak, zero_ulp);
            }
        }
        k_all.clear();
        v_all.clear();
        mx::synchronize();
        mx::clear_cache();
    }
    return 0;
}

int run_qsa(const Geo& g, int ctx) {
    mx::set_default_device(mx::Device::gpu);
    mx::set_cache_limit(size_t{512} << 20);
    check_flash_batch_qsa_single_pass();
    check_flash_batch_qsa_two_pass();
    // K1: selector. Lanes of different lengths and tails, random and tied scores.
    for (int lanes : {2, 3, 4}) {
        for (int base : {600, 4097, 50001, 70000}) {
            std::vector<Array> scores;
            std::vector<int> key_tokens;
            for (int r = 0; r < lanes; ++r) {
                const int blocks = base + 37 * r;
                auto sc = mx::random::normal({4, 1, blocks}, mx::float32, 0.0f, 1.0f, mx::random::key(base + r));
                if (r == 1) {
                    sc = mx::floor(sc * Array(2.0f));  // ties
                }
                mx::eval(sc);
                scores.push_back(sc);
                key_tokens.push_back(4 * blocks + (r + base) % 4);
            }
            auto batched = vf::flash_batch_qsa::tokens(scores, key_tokens);
            CHECK(batched.has_value(), "batched selector declined %d lanes at %d blocks", lanes, base);
            if (!batched) continue;
            for (int r = 0; r < lanes; ++r) {
                auto one = vf::qsa_singleton::tokens(scores[r], key_tokens[r]);
                CHECK(one.has_value(), "one-lane selector declined");
                if (one) {
                    auto b = mx::contiguous((*batched)[r]);
                    mx::eval(b, *one);
                    CHECK(mismatches(b, *one) == 0, "selector lane %d/%d at %d blocks differs", r, lanes, base);
                }
            }
        }
    }
    std::printf("   selector: W = 2, 3, 4 lanes x 600..70,037 blocks equal the one-lane selector\n");
    // K2: indexed attention kernels (both geometries' head counts).
    for (int heads : {16, 24}) {
        for (int lanes : {2, 3, 4}) {
            std::vector<Array> q, k, v, idx;
            for (int r = 0; r < lanes; ++r) {
                const int keys = 3000 + 500 * r;
                q.push_back(normal({1, heads, 256}, 300 + r, 1.0f));
                // Strided cache views: capacity beyond the active prefix.
                auto kc = normal({2, keys + 64, 256}, 400 + r, 1.0f);
                auto vc = normal({2, keys + 64, 256}, 500 + r, 1.0f);
                k.push_back(mx::slice(kc, {0, 0, 0}, {2, keys, 256}));
                v.push_back(mx::slice(vc, {0, 0, 0}, {2, keys, 256}));
                auto ids = mx::sort(mx::slice(mx::random::permutation(keys, mx::random::key(600 + r)), {0}, {2048 + r % 4}));
                idx.push_back(mx::reshape(mx::astype(ids, mx::int32), {1, -1}));
            }
            auto all = vf::flash_batch_qsa::launch(q, k, v, idx);
            for (int r = 0; r < lanes; ++r) {
                auto one = one_lane_indexed(q[r], k[r], v[r], idx[r]);
                auto b = mx::slice(all, {r, 0, 0}, {r + 1, heads, 256});
                mx::eval(b, one);
                CHECK(mismatches(mx::contiguous(b), one) == 0, "indexed attention lane %d/%d (%d heads) differs",
                      r, lanes, heads);
            }
        }
    }
    std::printf("   indexed attention: W = 2, 3, 4 lanes, 16 and 24 heads equal the one-lane kernels\n");

    // K4: verify-pair selector of W lanes (2W rows) against each lane's two-row selector.
    for (int lanes : {2, 3, 4}) {
        for (int base : {600, 4097, 50001, 70000}) {
            std::vector<Array> scores;
            std::vector<int> blocks, key_tokens;
            std::vector<std::array<Array, 2>> expected;
            for (int n = 0; n < lanes; ++n) {
                const int last = base + 37 * n;
                // Row 0 sees one block less whenever row 1 completes a block.
                const int first = last - (n % 2);
                auto bank = mx::random::normal({last, 128}, mx::float32, 0.0f, 1.0f, mx::random::key(base + 11 * n));
                if (n == 1) {
                    bank = mx::floor(bank * Array(2.0f));  // tied scores
                }
                auto queries = mx::astype(mx::random::normal({2, 4, 128}, mx::float32, 0.0f, 1.0f,
                                                             mx::random::key(base + 11 * n + 5)), mx::bfloat16);
                mx::eval(bank, queries);
                // Row 1 completes a block (row 0 then holds tail 3) or both share a block.
                const int t1 = 4 * last + (n % 2 ? 0 : 1 + (n + base) % 3);
                const int t0 = t1 - 1;
                auto one = vf::qsa_singleton::pair_tokens(queries, bank, {first, last}, {t0, t1});
                CHECK(one.has_value(), "one-lane pair selector declined");
                if (!one) continue;
                expected.push_back(*one);
                scores.push_back(vf::qsa_singleton::pair_head_scores(queries, bank));
                blocks.insert(blocks.end(), {first, last});
                key_tokens.insert(key_tokens.end(), {t0, t1});
            }
            auto batched = vf::flash_batch_qsa::pair_tokens(scores, blocks, key_tokens);
            CHECK(batched.has_value(), "batched pair selector declined %d lanes at %d blocks", lanes, base);
            if (!batched || static_cast<int>(expected.size()) != lanes) continue;
            for (int r = 0; r < 2 * lanes; ++r) {
                auto b = mx::contiguous((*batched)[r]);
                const auto& e = expected[r / 2][r % 2];
                mx::eval(b, e);
                CHECK(b.shape() == e.shape() && mismatches(b, e) == 0, "pair selector row %d/%d at %d blocks differs",
                      r, 2 * lanes, base);
            }
        }
    }
    std::printf("   pair selector: W = 2, 3, 4 lanes (2W rows) x 600..70,037 blocks equal each lane's pair selector\n");
    // K5: 2W-row indexed attention, both rows of a pair reading one strided cache.
    for (int heads : {16, 24}) {
        for (int lanes : {2, 3, 4}) {
            std::vector<Array> q, k, v, idx, row_k, row_v;
            for (int n = 0; n < lanes; ++n) {
                const int keys = 3000 + 500 * n;
                auto kc = normal({2, keys + 64, 256}, 700 + n, 1.0f);
                auto vc = normal({2, keys + 64, 256}, 800 + n, 1.0f);
                k.push_back(mx::slice(kc, {0, 0, 0}, {2, keys, 256}));
                v.push_back(mx::slice(vc, {0, 0, 0}, {2, keys, 256}));
                for (int j = 0; j < 2; ++j) {
                    const int end = keys - 1 + j;
                    q.push_back(normal({1, heads, 256}, 900 + 2 * n + j, 1.0f));
                    row_k.push_back(mx::slice(kc, {0, 0, 0}, {2, end, 256}));
                    row_v.push_back(mx::slice(vc, {0, 0, 0}, {2, end, 256}));
                    auto ids = mx::sort(mx::slice(mx::random::permutation(end, mx::random::key(1000 + 2 * n + j)),
                                                  {0}, {2048 + (n + j) % 4}));
                    idx.push_back(mx::reshape(mx::astype(ids, mx::int32), {1, -1}));
                }
            }
            auto all = vf::flash_batch_qsa::launch(q, k, v, idx, 2);
            {
                // The selector's packed [2W, 2051] output read in place (rows past the tail unset).
                std::vector<Array> rows;
                for (auto& row : idx) {
                    rows.push_back(mx::concatenate({row, mx::full({1, 2051 - row.shape(1)}, -7, mx::int32)}, 1));
                }
                auto packed = mx::concatenate(rows, 0);
                auto in_place = vf::flash_batch_qsa::launch(q, k, v, idx, 2, &packed);
                mx::eval(all, in_place);
                CHECK(mismatches(in_place, all) == 0, "in-place token rows differ (%d lanes, %d heads)", lanes, heads);
            }
            for (int r = 0; r < 2 * lanes; ++r) {
                auto one = one_lane_indexed(q[r], row_k[r], row_v[r], idx[r]);
                auto b = mx::slice(all, {r, 0, 0}, {r + 1, heads, 256});
                mx::eval(b, one);
                CHECK(mismatches(mx::contiguous(b), one) == 0, "pair indexed attention row %d/%d (%d heads) differs",
                      r, 2 * lanes, heads);
            }
        }
    }
    std::printf("   pair indexed attention: W = 2, 3, 4 lanes (2W rows), 16 and 24 heads equal the one-lane kernels\n");

    // K3: batch decode through the batched route against one-lane decodes.
    auto* handle = make_model(g, false);
    std::vector<float> logits(vf::vocabulary);
    std::vector<void*> singles, batch;
    std::vector<uint32_t> tokens;
    std::vector<int> at;
    for (int lane = 0; lane < 4; ++lane) {
        const auto ids = prompt(ctx - 131 * lane, 70 + lane);
        for (auto* set : {&singles, &batch}) {
            void* s = nullptr;
            ok(vf_text_session_new_bounded(handle, ctx + 64, &s, error_buffer, sizeof(error_buffer)), "session");
            const auto seed = prefill(s, ids, logits);
            if (set == &singles) {
                tokens.push_back(seed);
                at.push_back(static_cast<int>(ids.size()));
            }
            set->push_back(s);
        }
    }
    const auto before = vf::flash_batch_attention::sparse_lane_layers;
    const auto select_before = vf::flash_batch_qsa::select_calls;
    const std::vector<std::vector<int>> schedule{{0, 1, 2, 3}, {0, 1, 2, 3}, {1, 2, 3}, {0, 3}, {0, 1, 2, 3}};
    for (size_t step = 0; step < schedule.size(); ++step) {
        const auto& active = schedule[step];
        std::vector<vf::DecodeLane> lanes;
        for (int lane : active) {
            lanes.push_back({static_cast<vf::Session*>(batch[lane]), tokens[lane], at[lane]});
        }
        std::vector<uint32_t> next(lanes.size());
        std::vector<float> margins(lanes.size());
        ok(vf_flash_decode_batch_p(lanes.data(), lanes.size(), next.data(), margins.data(),
                                   vf::precision::exact, nullptr, error_buffer, sizeof(error_buffer)),
           "batch decode");
        for (size_t i = 0; i < active.size(); ++i) {
            const int lane = active[i];
            const uint32_t expect = decode(singles[lane], tokens[lane], at[lane], logits);
            const float margin = vf::top_two_margin(logits);
            CHECK(next[i] == expect && std::memcmp(&margin, &margins[i], 4) == 0,
                  "width %zu lane %d step %zu: token %u vs %u, margin %.9g vs %.9g", active.size(), lane, step,
                  next[i], expect, margins[i], margin);
            tokens[lane] = expect;
            ++at[lane];
        }
    }
    const auto& after = vf::flash_batch_attention::sparse_lane_layers;
    const auto& select_after = vf::flash_batch_qsa::select_calls;
    std::printf("   batch decode == one-lane decode; batched sparse layers W2/W3/W4: %llu/%llu/%llu, "
                "batched selector W2/W3/W4: %llu/%llu/%llu, batched attention W4: %llu\n",
                (unsigned long long)(after[2] - before[2]), (unsigned long long)(after[3] - before[3]),
                (unsigned long long)(after[4] - before[4]),
                (unsigned long long)(select_after[2] - select_before[2]),
                (unsigned long long)(select_after[3] - select_before[3]),
                (unsigned long long)(select_after[4] - select_before[4]),
                (unsigned long long)vf::flash_batch_qsa::attention_calls[4]);
    CHECK(after[4] > before[4] && select_after[4] > select_before[4], "the batched QSA route was not taken");
    for (auto* s : singles) vf_text_session_free(s);
    for (auto* s : batch) vf_text_session_free(s);
    vf_text_model_free(handle);
    return 0;
}

int run_batch_decode_resumes_mtp(const Geo& g) {
    mx::set_cache_limit(size_t{512} << 20);
    auto* handle = make_model(g, true);
    std::vector<float> logits(vf::vocabulary), expected_logits(vf::vocabulary);
    std::array<vf::MtpLane, 2> lanes{};
    std::array<vf::Session*, 2> reference{};
    std::array<uint32_t, 2> ref_tok{};
    std::array<int32_t, 2> ref_pos{};

    for (int n = 0; n < 2; ++n) {
        const auto ids = prompt(15 - n, 90 + n);
        auto seed = [&](vf::Session*& output) {
            void* raw = nullptr;
            ok(vf_text_session_new_bounded(handle, 64, &raw, error_buffer, sizeof(error_buffer)), "session");
            output = static_cast<vf::Session*>(raw);
            ok(vf_text_mtp_enable(raw, error_buffer, sizeof(error_buffer)), "mtp enable");
            const auto token = prefill(raw, ids, logits);
            uint32_t proposal = 0;
            ok(vf_text_mtp_draft(raw, token, &proposal, error_buffer, sizeof(error_buffer)), "draft");
            return std::pair{token, proposal};
        };
        auto [token, proposal] = seed(lanes[n].session);
        CHECK(seed(reference[n]) == (std::pair{token, proposal}), "different reference seed");
        lanes[n].tok0 = token;
        lanes[n].draft1 = proposal;
        lanes[n].position = static_cast<int32_t>(ids.size());
        ref_tok[n] = token;
        ref_pos[n] = static_cast<int32_t>(ids.size());
    }

    std::array<vf::MtpStep, 2> verified{};
    ok(vf_flash_verify_mtp2_batch(lanes.data(), 2, verified.data(), 0, nullptr, error_buffer, sizeof(error_buffer)),
       "initial batch verify");
    for (int n = 0; n < 2; ++n) {
        vf::MtpStep ref_step{};
        ok(vf_text_verify_mtp2(reference[n], ref_tok[n], lanes[n].draft1, ref_pos[n], 2, &ref_step,
                               nullptr, logits.size(), 0, nullptr, error_buffer, sizeof(error_buffer)),
           "initial serial verify");
        CHECK(std::memcmp(&verified[n], &ref_step, sizeof(vf::MtpStep)) == 0, "initial verify mismatch");
        lanes[n].tok0 = verified[n].tokens[verified[n].count - 1];
        lanes[n].position += static_cast<int32_t>(verified[n].count);
        ref_tok[n] = ref_step.tokens[ref_step.count - 1];
        ref_pos[n] += static_cast<int32_t>(ref_step.count);
    }

    // Run two plain batched decode steps so both consumed and unconsumed head states fold cleanly.
    for (int step = 0; step < 2; ++step) {
        std::array<vf::DecodeLane, 2> decode_lanes{};
        std::array<uint32_t, 2> next_batch{};
        for (int n = 0; n < 2; ++n) {
            decode_lanes[n] = {lanes[n].session, lanes[n].tok0, lanes[n].position};
        }
        ok(vf_flash_decode_batch_p(decode_lanes.data(), 2, next_batch.data(), nullptr,
                                   vf::precision::exact, nullptr, error_buffer, sizeof(error_buffer)),
           "plain batch decode");
        for (int n = 0; n < 2; ++n) {
            const auto next_ref = decode(reference[n], ref_tok[n], ref_pos[n], expected_logits);
            CHECK(next_batch[n] == next_ref, "plain batch decode token mismatch");
            CHECK(vf_text_mtp_ready(lanes[n].session), "Flash batch decode must keep MTP ready");
            lanes[n].tok0 = next_batch[n];
            lanes[n].position += 1;
            ref_tok[n] = next_ref;
            ref_pos[n] += 1;
        }
    }

    // Drop back to W=1 on lane 0 and verify resumed MTP matches serial decode at 0 ULP.
    uint32_t draft_batch = 0;
    uint32_t draft_ref = 0;
    ok(vf_text_mtp_draft(lanes[0].session, lanes[0].tok0, &draft_batch, error_buffer, sizeof(error_buffer)),
       "resumed draft");
    ok(vf_text_mtp_draft(reference[0], ref_tok[0], &draft_ref, error_buffer, sizeof(error_buffer)),
       "reference resumed draft");
    CHECK(draft_batch == draft_ref, "resumed Flash MTP draft mismatch");

    vf::MtpStep got{};
    vf::MtpStep expected{};
    std::vector<float> verify_logits(2 * vf::vocabulary), expected_verify_logits(2 * vf::vocabulary);
    ok(vf_text_verify_mtp2(lanes[0].session, lanes[0].tok0, draft_batch, lanes[0].position, 2, &got,
                           verify_logits.data(), vf::vocabulary, 0, nullptr, error_buffer, sizeof(error_buffer)),
       "resumed W=1 verify");
    ok(vf_text_verify_mtp2(reference[0], ref_tok[0], draft_ref, ref_pos[0], 2, &expected,
                           expected_verify_logits.data(), vf::vocabulary, 0, nullptr, error_buffer, sizeof(error_buffer)),
       "reference W=1 verify");
    CHECK(std::memcmp(&got, &expected, sizeof(vf::MtpStep)) == 0, "resumed W=1 Flash verify mismatch");
    CHECK(std::memcmp(verify_logits.data(), expected_verify_logits.data(),
                      verify_logits.size() * sizeof(float)) == 0,
          "resumed W=1 Flash 2*vocab verify logits mismatch");

    const auto next_tok_batch = decode(lanes[0].session, got.tokens[got.count - 1],
                                       lanes[0].position + static_cast<int32_t>(got.count), logits);
    const auto next_tok_ref = decode(reference[0], expected.tokens[expected.count - 1],
                                     ref_pos[0] + static_cast<int32_t>(expected.count), expected_logits);
    CHECK(next_tok_batch == next_tok_ref &&
          std::memcmp(logits.data(), expected_logits.data(), logits.size() * sizeof(float)) == 0,
          "resumed W=1 post-verify logits mismatch");

    for (int n = 0; n < 2; ++n) {
        vf_text_session_free(lanes[n].session);
        vf_text_session_free(reference[n]);
    }

    // Verify per-row failure isolation with health and whole-batch invalidation without health.
    auto& model = *static_cast<vf::Model*>(handle);
    const auto scales_name = std::string(vf::embedding_name) + ".scales";
    const auto original_scales = model.weights.get(scales_name);
    constexpr uint32_t poisoned = 248113;
    auto bad_scales = mx::full({1, original_scales.shape(1)}, std::numeric_limits<float>::quiet_NaN(),
                               original_scales.dtype());
    auto poison = mx::slice_update(original_scales, bad_scales, {poisoned, 0},
                                   {poisoned + 1, original_scales.shape(1)});
    mx::eval(poison);
    for (const bool with_health : {true, false}) {
        std::array<vf::Session*, 2> fault{};
        vf::Session* ctrl = nullptr;
        std::array<uint32_t, 2> tok{};
        std::array<int32_t, 2> pos{};
        for (int n = 0; n < 2; ++n) {
            const auto ids = prompt(15 - n, 110 + n);
            void* raw = nullptr;
            ok(vf_text_session_new_bounded(handle, 64, &raw, error_buffer, sizeof(error_buffer)), "fault session");
            fault[n] = static_cast<vf::Session*>(raw);
            ok(vf_text_mtp_enable(raw, error_buffer, sizeof(error_buffer)), "fault mtp enable");
            tok[n] = prefill(raw, ids, logits);
            pos[n] = static_cast<int32_t>(ids.size());
            if (n == 0) {
                void* ctrl_raw = nullptr;
                ok(vf_text_session_new_bounded(handle, 64, &ctrl_raw, error_buffer, sizeof(error_buffer)), "ctrl session");
                ctrl = static_cast<vf::Session*>(ctrl_raw);
                ok(vf_text_mtp_enable(ctrl_raw, error_buffer, sizeof(error_buffer)), "ctrl mtp enable");
                CHECK(prefill(ctrl_raw, ids, expected_logits) == tok[0], "ctrl seed mismatch");
            }
        }
        tok[1] = poisoned;
        model.weights.tensors.insert_or_assign(scales_name, poison);
        std::array<vf::DecodeLane, 2> decode_lanes{
            vf::DecodeLane{fault[0], tok[0], pos[0]},
            vf::DecodeLane{fault[1], tok[1], pos[1]},
        };
        std::array<uint32_t, 2> next_fault{};
        std::array<vf::precision::Health, 2> health{};
        const int rc = vf_flash_decode_batch_p(
            decode_lanes.data(), 2, next_fault.data(), nullptr, vf::precision::exact,
            with_health ? health.data() : nullptr, error_buffer, sizeof(error_buffer));
        model.weights.tensors.insert_or_assign(scales_name, original_scales);
        if (with_health) {
            ok(rc, "Flash mixed health batch decode");
            CHECK(health[0].finite != 0 && health[1].finite == 0, "expected Flash mixed health flags");
            CHECK(vf_text_mtp_ready(fault[0]), "healthy Flash lane must keep MTP ready");
            CHECK(!vf_text_mtp_ready(fault[1]), "failed Flash lane must invalidate MTP");
            const auto next_ctrl = decode(ctrl, tok[0], pos[0], expected_logits);
            CHECK(next_fault[0] == next_ctrl, "healthy Flash lane token mismatch");
            uint32_t d_fault = 0, d_ctrl = 0;
            ok(vf_text_mtp_draft(fault[0], next_fault[0], &d_fault, error_buffer, sizeof(error_buffer)), "fault draft");
            ok(vf_text_mtp_draft(ctrl, next_ctrl, &d_ctrl, error_buffer, sizeof(error_buffer)), "ctrl draft");
            CHECK(d_fault == d_ctrl, "healthy Flash lane resumed draft mismatch");
        } else {
            CHECK(rc != 0, "non-finite Flash batch without health must fail");
            CHECK(!vf_text_mtp_ready(fault[0]) && !vf_text_mtp_ready(fault[1]),
                  "throwing Flash batch decode must invalidate MTP on all lanes");
        }
        vf_text_session_free(fault[0]);
        vf_text_session_free(fault[1]);
        vf_text_session_free(ctrl);
    }

    vf_text_model_free(handle);
    std::puts("PASS: Flash batch decode preserves MTP and resumes W=1 at 0 ULP");
    return 0;
}

int run_wide_decode_parity(const Geo& g) {
    mx::set_cache_limit(size_t{512} << 20);
    auto* handle = make_model(g, false);
    std::vector<float> logits(vf::vocabulary);
    for (const size_t width : {size_t{5}, size_t{8}}) {
        std::vector<vf::Session*> batch_sessions(width, nullptr);
        std::vector<vf::Session*> ref_sessions(width, nullptr);
        std::vector<uint32_t> batch_tok(width, 0), ref_tok(width, 0);
        std::vector<int32_t> batch_pos(width, 0), ref_pos(width, 0);
        for (size_t n = 0; n < width; ++n) {
            const auto ids = prompt(10 + static_cast<int>(n), 140 + static_cast<int>(n));
            auto seed = [&](vf::Session*& out) {
                void* raw = nullptr;
                ok(vf_text_session_new_bounded(handle, 64, &raw, error_buffer, sizeof(error_buffer)), "session");
                out = static_cast<vf::Session*>(raw);
                return prefill(raw, ids, logits);
            };
            batch_tok[n] = seed(batch_sessions[n]);
            ref_tok[n] = seed(ref_sessions[n]);
            CHECK(batch_tok[n] == ref_tok[n], "wide decode prefill seed mismatch");
            batch_pos[n] = static_cast<int32_t>(ids.size());
            ref_pos[n] = static_cast<int32_t>(ids.size());
        }
        for (int step = 0; step < 2; ++step) {
            std::vector<vf::DecodeLane> lanes;
            lanes.reserve(width);
            for (size_t n = 0; n < width; ++n) {
                lanes.push_back({batch_sessions[n], batch_tok[n], batch_pos[n]});
            }
            std::vector<uint32_t> next_batch(width, 0);
            std::vector<float> margins_batch(width, 0.0f);
            ok(vf_flash_decode_batch_p(lanes.data(), width, next_batch.data(), margins_batch.data(),
                                       vf::precision::exact, nullptr, error_buffer, sizeof(error_buffer)),
               "wide plain batch decode");
            for (size_t n = 0; n < width; ++n) {
                const uint32_t next_ref = decode(ref_sessions[n], ref_tok[n], ref_pos[n], logits);
                const float margin_ref = vf::top_two_margin(logits);
                CHECK(next_batch[n] == next_ref, "Flash wide plain decode token mismatch");
                CHECK(std::memcmp(&margins_batch[n], &margin_ref, sizeof(float)) == 0,
                      "Flash wide plain decode margin mismatch");
                batch_tok[n] = next_batch[n];
                batch_pos[n] += 1;
                ref_tok[n] = next_ref;
                ref_pos[n] += 1;
            }
        }
        std::vector<vf::DecodeLane> lanes;
        std::vector<vf::sampling::Params> params(width);
        std::vector<const uint32_t*> masks(width, nullptr);
        std::vector<size_t> mask_words(width, 0);
        std::vector<const uint32_t*> seen(width, nullptr);
        std::vector<size_t> seen_words(width, 0);
        std::vector<uint32_t> next_sampled(width, 0);
        std::vector<uint8_t> ok_flags(width, 0);
        lanes.reserve(width);
        for (size_t n = 0; n < width; ++n) {
            lanes.push_back({batch_sessions[n], batch_tok[n], batch_pos[n]});
            params[n].seed = 200u + n;
            params[n].abs_pos = static_cast<uint64_t>(batch_pos[n]);
            params[n].temperature = (n % 2 == 0) ? 0.0f : 0.75f;
            params[n].top_p_q20 = (n % 2 == 0) ? vf::sampling::top_p_one : 943718u;
            params[n].top_k = (n % 2 == 0) ? 0u : 16u;
        }
        ok(vf_text_decode_sampled_batch(
               lanes.data(), width, params.data(), masks.data(), mask_words.data(),
               seen.data(), seen_words.data(), next_sampled.data(), ok_flags.data(),
               0, 1, vf::precision::exact, error_buffer, sizeof(error_buffer)),
           "wide sampled batch decode");
        for (size_t n = 0; n < width; ++n) {
            CHECK(ok_flags[n] != 0, "Flash wide sampled decode failed lane");
            (void)decode(ref_sessions[n], ref_tok[n], ref_pos[n], logits);
            uint32_t sampled_ref = 0;
            ok(vf_sample_scores_f32(logits.data(), vf::vocabulary, &params[n], nullptr, 0, nullptr, 0,
                                    &sampled_ref, error_buffer, sizeof(error_buffer)),
               "reference sample");
            CHECK(next_sampled[n] == sampled_ref, "Flash wide sampled decode token mismatch");
        }
        for (size_t n = 0; n < width; ++n) {
            vf_text_session_free(batch_sessions[n]);
            vf_text_session_free(ref_sessions[n]);
        }
    }
    vf_text_model_free(handle);
    std::puts("PASS: Flash wide plain and sampled decode W=5 and W=8 match W=1 at 0 ULP");
    return 0;
}

void check_no_pipeline(const std::string& description) {
    for (const auto& name : pipeline_counter::take()) {
        CHECK(false, "%s built %s", description.c_str(), name.c_str());
    }
}

// Fail for each pipeline that reads scores. Load must build them all.
void check_readouts_loaded(const std::string& description) {
    for (const auto& name : pipeline_counter::take()) {
        CHECK(name.find("readout") == std::string::npos && name.find("argmax") == std::string::npos,
              "%s built %s", description.c_str(), name.c_str());
    }
}

// Four drafted sessions with their greedy tokens, which decide whether a draft is accepted. All
// tokens are in the smallest draft shortlist, so a head reads more scores only after `set_tier`.
struct NarrowBatch {
    using Tier = vf::flash_mtp::DraftTier;
    static constexpr int width = 4, context = 300, length = 64;
    std::vector<std::vector<uint32_t>> greedy;
    std::vector<vf::MtpLane> lanes;
    uint32_t reference_plan;

    NarrowBatch(void* handle, uint32_t plan) : reference_plan(plan) {
        std::vector<float> logits(vf::vocabulary);
        std::vector<vf::DecodeLane> reference;
        for (int n = 0; n < width; ++n) {
            auto ids = prompt(context - 37 * n, 50 + n);
            for (auto& id : ids) {
                if (id != eos_token) id %= vf::flash_mtp::shortlist_a;
            }
            const auto session = [&] {
                void* raw = nullptr;
                ok(vf_text_session_new_bounded(handle, context + length, &raw, error_buffer, sizeof(error_buffer)),
                   "session");
                return static_cast<vf::Session*>(raw);
            };
            auto* drafted = session();
            ok(vf_text_mtp_enable(drafted, error_buffer, sizeof(error_buffer)), "mtp enable");
            const auto seed = prefill(drafted, ids, logits);
            pipeline_counter::take();
            uint32_t draft = 0;
            ok(vf_text_mtp_draft(drafted, seed, &draft, error_buffer, sizeof(error_buffer)), "draft");
            check_readouts_loaded("the first draft");
            CHECK(drafted->flash_mtp->shortlist.tier() == Tier::a, "lane %d starts above the smallest shortlist", n);
            const int position = static_cast<int>(ids.size());
            lanes.push_back({drafted, seed, draft, position});
            auto* plain = session();
            CHECK(prefill(plain, ids, logits) == seed, "lane %d reference seed", n);
            reference.push_back({plain, seed, position});
            greedy.push_back({seed});
        }
        // The full width decodes the reference, so it cannot hide a pipeline of a narrower step.
        pipeline_counter::take();
        for (int step = 1; step < length; ++step) {
            std::array<uint32_t, width> next{};
            std::array<vf::precision::Health, width> health{};
            ok(vf_flash_decode_batch_p(reference.data(), width, next.data(), nullptr, plan,
                                       health.data(), error_buffer, sizeof(error_buffer)), "reference decode");
            for (int n = 0; n < width; ++n) {
                CHECK(health[n].finite && next[n] < vf::flash_mtp::shortlist_a, "reference lane %d token %u", n, next[n]);
                greedy[n].push_back(next[n]);
                reference[n].token = next[n];
                ++reference[n].position;
            }
        }
        check_readouts_loaded("the reference decode");
        for (auto& lane : reference) vf_text_session_free(lane.session);
    }

    ~NarrowBatch() {
        for (auto& lane : lanes) vf_text_session_free(lane.session);
    }
    NarrowBatch(const NarrowBatch&) = delete;
    NarrowBatch& operator=(const NarrowBatch&) = delete;

    uint32_t token(int n, int offset) const {
        return greedy[n].at(lanes[n].position - (context - 37 * n) + offset);
    }

    void commit(int n, const vf::MtpStep& step) {
        lanes[n].position += static_cast<int32_t>(step.count);
        lanes[n].tok0 = step.tokens[step.count - 1];
    }

    // Commit a token that needs `tier` after low tokens, so the next draft of the lane reads it.
    void set_tier(int n, Tier tier) {
        constexpr int low_tokens = 64;
        const std::vector<uint32_t> low(low_tokens, 1);
        const auto next = lanes[n].position + 1;
        auto& shortlist = lanes[n].session->flash_mtp->shortlist;
        shortlist = {};
        shortlist.prefill(low, next - low_tokens);
        if (tier != Tier::a) {
            const uint32_t high = tier == Tier::b ? vf::flash_mtp::shortlist_a : vf::flash_mtp::shortlist_b;
            shortlist.commit({&high, 1}, next);
        }
        CHECK(shortlist.tier() == tier, "lane %d did not reach its shortlist tier", n);
    }

    // Decode one row in each of the first `count` lanes. Their heads fold the rows.
    void decode(int count, uint32_t plan) {
        std::array<uint32_t, width> next{};
        std::array<vf::precision::Health, width> health{};
        if (count == 1) {
            const auto pos = positions(lanes[0].position, 1);
            const auto steps_before = vf::flash_decode_eval::counts.steps;
            ok(vf_text_decode_p(lanes[0].session, &lanes[0].tok0, pos.data(), 1, nullptr, 0, nullptr,
                                vf::vocabulary, next.data(), plan, health.data(), error_buffer, sizeof(error_buffer)),
               "single decode");
            CHECK(vf::flash_decode_eval::counts.steps > steps_before,
                  "single Flash decode did not enter flash_decode_eval path");
        } else {
            std::vector<vf::DecodeLane> rows;
            for (int n = 0; n < count; ++n) rows.push_back({lanes[n].session, lanes[n].tok0, lanes[n].position});
            ok(vf_flash_decode_batch_p(rows.data(), count, next.data(), nullptr, plan, health.data(), error_buffer,
                                       sizeof(error_buffer)), "batch decode");
        }
        for (int n = 0; n < count; ++n) {
            CHECK(health[n].finite, "W=%d decode lane %d is not finite", count, n);
            ++lanes[n].position;
            lanes[n].tok0 = next[n];
        }
    }

    // Verify eight copy rows of the first lane, of which `committed` match its greedy tokens.
    void verify_copy(int committed) {
        std::array<uint32_t, vf::flash_mtp::max_verify_rows> rows{};
        for (int r = 0; r < static_cast<int>(rows.size()); ++r) {
            rows[r] = r < committed ? token(0, r) : other(token(0, r));
        }
        vf::MtpStep step{};
        {
            auto& session = *lanes[0].session;
            const vf::precision::Scope scope(vf::call_context(&session.model, vf::precision::exact,
                                                              vf::precision::Phase::decode, nullptr, 0));
            vf::verify_flash_mtp_rows(session, rows, lanes[0].position, step, {});
        }
        CHECK(step.count == static_cast<uint32_t>(committed), "copy rows committed %u of %d rows", step.count,
              committed);
        commit(0, step);
    }

    // Verify the first `count` lanes. The first `accepted` of them get their greedy token as draft.
    void verify(int count, int accepted, uint32_t plan) {
        for (int n = 0; n < count; ++n) {
            lanes[n].draft1 = n < accepted ? token(n, 1) : other(token(n, 1));
        }
        std::array<vf::MtpStep, width> steps{};
        if (count == 1) {
            const auto& lane = lanes.front();
            ok(vf_text_verify_mtp2(lane.session, lane.tok0, lane.draft1, lane.position, 2, steps.data(), nullptr,
                                   vf::vocabulary, plan, nullptr, error_buffer, sizeof(error_buffer)), "single verify");
        } else {
            ok(vf_flash_verify_mtp2_batch(lanes.data(), count, steps.data(), plan, nullptr, error_buffer,
                                          sizeof(error_buffer)), "batch verify");
        }
        for (int n = 0; n < count; ++n) {
            // A plan with other arithmetic than the reference can pick another token.
            CHECK(plan != reference_plan || steps[n].count == (n < accepted ? 2u : 1u),
                  "W=%d accepted=%d lane %d committed %u rows", count, accepted, n, steps[n].count);
            commit(n, steps[n]);
        }
    }

private:
    static uint32_t other(uint32_t token) { return (token + 7) % vf::flash_mtp::shortlist_a; }
};

// Lanes that finish at different times shrink the batch, each lane commits one or two rows, and
// each head picks its own shortlist. After load and full-width steps, no such step may build a
// Metal pipeline. Load alone must build the pipelines that read scores.
void run_narrow_tail(const Geo& g) {
    using Tier = NarrowBatch::Tier;
    trunk_layers = 4;
    mx::set_cache_limit(size_t{512} << 20);
    pipeline_counter::install();
    auto* handle = make_model(g, true, false, true);
    const auto& model = *static_cast<vf::Model*>(handle);
    CHECK(model.flash_mtp->shortlist, "the draft head has no shortlist");
    CHECK(!pipeline_counter::take().empty(), "the pipeline counter saw no pipeline");
    mx::synchronize();
    const auto active = mx::get_active_memory();
    const auto calls = vf::row_exact_qmv::calls;
    const auto prep = vf::flash_batch_qk_prep::dispatches;
    const auto pair = vf::flash_mtp::pair_lane_layers;
    const auto sparse = vf::flash_batch_attention::sparse_lane_layers;
    const auto updates = vf::qsa_singleton::bank_updates;
    const auto grows = vf::qsa_singleton::bank_grows;
    vf::prewarm_flash_mtp(model);
    mx::synchronize();
    check_no_pipeline("a second decode prewarm");
    CHECK(mx::get_active_memory() <= active, "a second decode prewarm kept scratch arrays");
    CHECK(vf::row_exact_qmv::calls == calls, "decode prewarm changed request statistics");
    CHECK(vf::flash_batch_qk_prep::dispatches == prep && vf::flash_mtp::pair_lane_layers == pair &&
          vf::flash_batch_attention::sparse_lane_layers == sparse &&
          vf::qsa_singleton::bank_updates == updates && vf::qsa_singleton::bank_grows == grows,
          "decode prewarm changed QSA request statistics");

    // Run NAX first, so an exact step cannot build a pipeline that a NAX step is missing. The
    // scheduler gives a single lane the exact plan.
    std::vector<std::pair<std::string, uint32_t>> plans{{"exact", vf::precision::exact}};
    if (vf::nax_verify_qmv::available()) {
        plans.insert(plans.begin(), {"NAX", vf::precision::c_verify_nax_qmv});
    }
    for (const auto& [name, plan] : plans) {
        const auto plan_at = [plan = plan](int count) { return count == 1 ? vf::precision::exact : plan; };
        {
            NarrowBatch batch(handle, plan);
            for (int count = 4; count > 0; --count) {
                pipeline_counter::take();
                batch.decode(count, plan_at(count));
                batch.decode(count, plan_at(count));
                if (count < 4) {
                    check_no_pipeline(name + " W=" + std::to_string(count) + " decode");
                }
            }
        }
        {
            NarrowBatch batch(handle, plan);
            batch.verify(4, 4, plan);
            batch.verify(4, 0, plan);
            pipeline_counter::take();
            const std::array<std::pair<const char*, std::array<Tier, 4>>, 4> cases{{
                {"one lane in the second shortlist", {Tier::b, Tier::a, Tier::a, Tier::a}},
                {"all lanes in the second shortlist", {Tier::b, Tier::b, Tier::b, Tier::b}},
                {"one lane out of the shortlists", {Tier::full, Tier::a, Tier::b, Tier::a}},
                {"all lanes out of the shortlists", {Tier::full, Tier::full, Tier::full, Tier::full}},
            }};
            for (const int count : {3, 2, 1, 4}) {
                for (const auto& [description, tiers] : cases) {
                    for (int n = 0; n < count; ++n) batch.set_tier(n, tiers[n]);
                    batch.verify(count, 0, plan_at(count));
                    check_no_pipeline(name + " W=" + std::to_string(count) + " with " + description);
                }
            }
        }
        for (const int first : {3, 4}) {
            NarrowBatch batch(handle, plan);
            batch.verify(4, 4, plan);
            batch.verify(4, 0, plan);
            pipeline_counter::take();
            for (int count = first; count > 0; --count) {
                for (int accepted = count; accepted >= 0; --accepted) {
                    batch.verify(count, accepted, plan_at(count));
                    check_no_pipeline(name + " W=" + std::to_string(count) + " with " +
                                      std::to_string(accepted) + " accepted drafts");
                }
            }
            if (plan == vf::precision::exact && vf::copy_draft_enabled()) {
                for (int committed = 1; committed <= vf::flash_mtp::max_verify_rows; ++committed) {
                    batch.verify_copy(committed);
                    check_no_pipeline("W=1 with " + std::to_string(committed) + " committed copy rows");
                }
            }
        }
    }
    vf_text_model_free(handle);
    std::puts("   checked widths 4 to 1 for new pipelines");
}

// Draft while a GPU command that reads the head K/V and index bank still runs. The appends must stay
// in place. The single drafts run first, and a batch draft then folds an accepted pair per lane.
void run_inflight_draft(const Geo& g) {
    constexpr int width = 4, capacity = 4096;
    using Sessions = std::array<vf::Session*, width>;
    using Tokens = std::array<uint32_t, width>;
    trunk_layers = 4;
    mx::set_cache_limit(size_t{512} << 20);
    auto* handle = make_model(g, true);
    const auto& model = *static_cast<vf::Model*>(handle);
    CHECK(model.flash_mtp->shortlist, "the draft head has no shortlist");
    Sessions busy{}, idle{};
    Tokens seeds{};
    std::vector<float> logits(vf::vocabulary);
    for (int n = 0; n < width; ++n) {
        // The single draft of an even lane and the batch draft of an odd lane complete an index block.
        const auto ids = prompt(2112 + 8 * n + (n % 2 ? 2 : 0), 70 + n);
        for (auto* sessions : {&busy, &idle}) {
            void* raw = nullptr;
            ok(vf_text_session_new_bounded(handle, capacity, &raw, error_buffer, sizeof(error_buffer)), "session");
            ok(vf_text_mtp_enable(raw, error_buffer, sizeof(error_buffer)), "mtp enable");
            seeds[n] = prefill(raw, ids, logits);
            (*sessions)[n] = static_cast<vf::Session*>(raw);
        }
    }
    const auto weight = mx::full({2048, 2048}, 1.0f / 2048, mx::float32);
    mx::eval(weight);

    const auto buffers = [](std::span<vf::Session* const> sessions) {
        std::vector<const Array*> out;
        for (const auto* session : sessions) {
            const auto& cache = session->flash_mtp->attention;
            for (const auto* bank : {&cache.keys, &cache.values, &cache.index_keys}) out.push_back(&bank->value());
        }
        return out;
    };
    const auto pointers = [&](const Sessions& sessions) {
        std::vector<const void*> out;
        for (const auto* buffer : buffers(sessions)) out.push_back(buffer->buffer().ptr());
        return out;
    };
    // The reads need the last product, so their command holds the buffers until all the work is done.
    const auto hold = [&](std::span<vf::Session* const> sessions) {
        mx::synchronize();
        const auto held = buffers(sessions);
        for (const auto* buffer : held) {
            CHECK(buffer->data_shared_ptr().use_count() == 1, "an idle head buffer has another owner");
        }
        auto product = weight;
        for (int n = 0; n < 256; ++n) product = mx::matmul(product, weight);
        const auto scale = mx::astype(mx::max(product), mx::bfloat16);
        auto read = scale;
        for (const auto* buffer : held) read = read + mx::sum(*buffer * scale);
        vf::async_eval(read);
        for (const auto* buffer : held) {
            CHECK(!read.is_available() && buffer->data_shared_ptr().use_count() > 1,
                  "a running command must hold every head buffer");
        }
    };
    const auto scope = [&](int lanes) {
        return vf::call_context(&model, vf::precision::exact, vf::precision::Phase::decode, nullptr, lanes);
    };
    // Fold one more row on a copy of each head. Its scores read the rows that the draft appended.
    const auto next_logits = [&](const vf::Session& session, uint32_t token) {
        const vf::precision::Scope route(scope(1));
        auto head = *session.flash_mtp;
        std::optional<Array> mixed;
        vf::flash_mtp_draft_token(model, head, *head.pending, Array(&token, {1}, mx::uint32),
                                  vf::flash_mtp::DraftTier::a, &mixed);
        return model.weights.linear(mixed.value(), vf::head_name);
    };
    const auto compare = [&](const char* name, const std::vector<const void*>& before, const Tokens& actual,
                             const Tokens& expected) {
        const auto after = pointers(busy);
        constexpr std::array banks{"keys", "values", "index keys"};
        for (size_t i = 0; i < before.size(); ++i) {
            CHECK(after[i] == before[i], "%s draft copied the held head %s of lane %zu", name, banks[i % 3], i / 3);
        }
        for (int n = 0; n < width; ++n) {
            CHECK(actual[n] == expected[n], "%s draft token of lane %d differs", name, n);
            check_spec_state(*busy[n], *idle[n]);
            CHECK(mismatches(next_logits(*busy[n], actual[n]), next_logits(*idle[n], expected[n])) == 0,
                  "%s draft logits of lane %d differ", name, n);
        }
        std::printf("   %s draft: compared head buffers, tokens, state and logits of %d lanes\n", name, width);
    };

    // The idle sessions draft first and build every pipeline, so a busy draft appends long before the
    // running command ends.
    const auto single = [&](const Sessions& sessions, int n) {
        uint32_t draft = 0;
        ok(vf_text_mtp_draft(sessions[n], seeds[n], &draft, error_buffer, sizeof(error_buffer)), "draft");
        return draft;
    };
    Tokens expected{}, actual{};
    for (int n = 0; n < width; ++n) expected[n] = single(idle, n);
    const auto before_single = pointers(busy);
    for (int n = 0; n < width; ++n) {
        hold(std::span(busy).subspan(n, 1));
        actual[n] = single(busy, n);
    }
    compare("single", before_single, actual, expected);

    const auto hidden = normal({2, 4 * g.hidden}, 90, 1.0f);
    mx::eval(hidden);
    const auto batch = [&](const Sessions& sessions) {
        const vf::precision::Scope route(scope(width));
        std::vector<vf::flash_mtp::State*> heads;
        std::vector<Array> rows, tokens;
        for (int n = 0; n < width; ++n) {
            heads.push_back(&*sessions[n]->flash_mtp);
            rows.push_back(hidden);
            const std::array pair{expected[n], seeds[n]};
            tokens.push_back(Array(pair.data(), {2}, mx::uint32));
        }
        const auto drafts = vf::flash_mtp_draft_tokens(model, heads, rows, tokens);
        std::vector<Array> roots{drafts};
        for (const auto* head : heads) vf::flash_mtp::retain(roots, *head);
        mx::eval(std::move(roots));
        Tokens out{};
        std::copy_n(drafts.data<uint32_t>(), width, out.begin());
        return out;
    };
    const auto batch_expected = batch(idle);
    const auto before_batch = pointers(busy);
    hold(busy);
    const auto batch_actual = batch(busy);
    compare("batch", before_batch, batch_actual, batch_expected);

    for (int n = 0; n < width; ++n) {
        vf_text_session_free(busy[n]);
        vf_text_session_free(idle[n]);
    }
    vf_text_model_free(handle);
}

void check_fuse_batch() {
    using namespace vf::flash_mtp;
    vf::precision::Context context;
    context.default_row_exact_qmv = true;
    const vf::precision::Scope route(context);
    for (const int hidden : {2048, 2560}) {
        const int width = streams * hidden;
        for (const int bits : {4, 8}) {
            Weights weights;
            const Layout layout{"mtp", "", ""};
            dense(weights, "embed.weight", normal({16, hidden}, 101, 0.1f));
            dense(weights, "mtp.pre_fc_norm_embedding.weight", normal({hidden}, 102, 0.1f));
            dense(weights, "mtp.pre_fc_norm_hidden.weight", normal({width}, 103, 0.1f));
            affine(weights, "mtp.fc_embedding", {hidden, hidden}, 64, bits, 104);
            affine(weights, "mtp.fc_hidden", {hidden, hidden}, 64, bits, 105);
            for (const int lanes : {2, 3, 4}) {
                for (int mask = 0; mask < (1 << lanes); ++mask) {
                    std::vector<Array> inputs, tokens;
                    int total = 0;
                    for (int lane = 0; lane < lanes; ++lane) {
                        const int count = 1 + ((mask >> lane) & 1);
                        total += count * streams;
                        const auto storage = normal({2 + count * width}, 106 + lane, 0.1f);
                        inputs.push_back(mx::reshape(mx::slice(storage, {2}, {2 + count * width}),
                                                     {count, width}));
                        tokens.push_back(mx::arange(2 * lane, 2 * lane + count, 1, mx::uint32));
                    }
                    const auto& calls = vf::row_exact_qmv::calls;
                    const auto before = calls[total];
                    const auto actual = fuse_batch(weights, layout, "embed", inputs, tokens);
                    CHECK(calls[total] == before + (total <= 16),
                          "unexpected full-width QMV count for %d rows", total);
                    for (int lane = 0; lane < lanes; ++lane) {
                        const auto expected = fuse(weights, layout, "embed", inputs[lane],
                                                   tokens[lane], true);
                        CHECK(mismatches(actual[lane], expected) == 0,
                              "batch fuse differs at H=%d Q%d W=%d mask=%d lane=%d",
                              hidden, bits, lanes, mask, lane);
                    }
                }
            }
        }
    }
}

void check_centered_norm_cohort() {
    using namespace vf::flash_mtp;
    for (int width : {8192, 10240}) {
        for (auto dtype : {mx::bfloat16, mx::float32}) {
            if (!centered_norm_cohort_probe(width, dtype)) {
                throw std::runtime_error("cohort centered norm differs from stock");
            }
        }
        // Use a four-byte offset and poison one row at a time across the segment boundary.
        const auto weight = mx::zeros({width}, mx::bfloat16);
        const auto raw = normal({2, width}, 110, 0.5f);
        constexpr std::array<uint16_t, 5> special{0x7fc0, 0x7f80, 0xff80, 0x0001, 0x8000};
        for (const uint16_t bits : special) {
            std::vector<uint16_t> storage(2 + 2 * width, 0x3f00);
            storage[2 + width] = bits;
            const Array packed(storage.data(), {static_cast<int>(storage.size())}, mx::uint16);
            const auto offset = mx::reshape(
                mx::view(mx::slice(packed, {2}, {2 + 2 * width}), mx::bfloat16), {2, width});
            mx::eval(offset);
            CHECK(offset.offset() == 4, "expected a four-byte BF16 slice offset");
            const std::array<ObserveRows, 2> full{{
                {offset, std::nullopt, true}, {raw, std::nullopt, true},
            }};
            const auto got = centered_norm_cohort(full, weight, mx::bfloat16, true);
            const auto stock = vf::attention_detail::centered_norm_stock(
                mx::concatenate({offset, raw}, 0), weight);
            CHECK(mismatches(got, stock) == 0, "cohort norm differs at width %d for BF16 %04x",
                  width, static_cast<unsigned>(bits));
        }
        const auto pending_raw = mx::full({5, width}, 0.5f, mx::bfloat16);
        const auto poison = mx::full({1, width}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
        const std::array<ObserveRows, 2> segments{{{pending_raw, poison}, {pending_raw, std::nullopt}}};
        const auto actual = centered_norm_cohort_launch(segments, weight);
        const auto expected = vf::attention_detail::centered_norm_stock(
            concatenate_observe_rows(segments), weight);
        const auto unaffected = rows(actual, 1, 9);
        const auto clean = rows(expected, 1, 9);
        if (!mx::all(mx::isnan(rows(actual, 0, 1))).item<bool>()
            || !mx::all(mx::equal(mx::view(unaffected, mx::uint16),
                                 mx::view(clean, mx::uint16))).item<bool>()) {
            throw std::runtime_error("cohort centered norm leaked a non-finite row");
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const std::string command = argc > 1 ? argv[1] : "all";
    std::string geo = "a3b";
    int ctx = 16384, ticks = 20;
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string key = argv[i];
        if (key == "--layers") trunk_layers = std::atoi(argv[i + 1]);
        else if (key == "--ctx") ctx = std::atoi(argv[i + 1]);
        else if (key == "--ticks") ticks = std::atoi(argv[i + 1]);
        else if (key == "--geometry") geo = argv[i + 1];
        else if (key == "--pattern") layer_pattern = argv[i + 1];
        else if (key == "--ple-layer") ple_index = std::atoi(argv[i + 1]);
    }
    try {
        const auto g = geometry(geo);
        mx::set_default_device(mx::Device::gpu);
        const auto& info = mx::device_info();
        if (auto it = info.find("architecture"); it != info.end()) {
            if (const auto* arch = std::get_if<std::string>(&it->second)) {
                std::printf("device %s, geometry %s\n", arch->c_str(), geo.c_str());
            }
        }
        if (command == "all") {
            pipeline_counter::install();
            (void)pipeline_counter::take();
            check_centered_norm_cohort();
            check_fuse_batch();
            check_streamed_draft_head(g);
            run_spec_draft(g);
            run_wide_spec(g);
            run_wide_qsa(g);
            run_copy_history();
            run_copy_draft(g, 15);
            run_copy_draft(g, flash_mtp_sparse_context);
            run_mtp_nonfinite(g, ctx);
            run_mtp_nonfinite(g, std::min(ctx, 15), true);
            run_batch_decode_resumes_mtp(g);
            run_wide_decode_parity(g);
            run_mtp(g, ctx);
            run_qsa(g, ctx);
            run_seg(g);
            run_qmv(ticks);
        } else if (command == "streamed-head") {
            check_streamed_draft_head(g);
        } else if (command == "spec-draft") {
            run_spec_draft(g);
        } else if (command == "wide-spec") {
            run_wide_spec(g);
        } else if (command == "wide-qsa") {
            run_wide_qsa(g);
        } else if (command == "copy-draft") {
            run_copy_history();
            run_copy_draft(g, 15);
            run_copy_draft(g, flash_mtp_sparse_context);
        } else if (command == "bench") {
            run_bench(g, ctx, ticks);
        } else if (command == "bench-mtp") {
            run_bench_mtp(g, ctx, ticks);
        } else if (command == "bench-qsa-2pass") {
            run_bench_qsa_2pass();
        } else if (command == "qsa") {
            pipeline_counter::install();
            (void)pipeline_counter::take();
            run_qsa(g, ctx);
        } else if (command == "seg") {
            run_seg(g);
        } else if (command == "mtp-nonfinite") {
            run_mtp_nonfinite(g, ctx);
            run_mtp_nonfinite(g, std::min(ctx, 15), true);
        } else if (command == "mtp" || command == "mtp-mxfp4") {
            run_batch_decode_resumes_mtp(g);
            run_wide_decode_parity(g);
            run_mtp(g, ctx, command == "mtp-mxfp4");
        } else if (command == "narrow-tail") {
            run_narrow_tail(g);
        } else if (command == "inflight-draft") {
            run_inflight_draft(g);
        } else if (command == "qmv") {
            run_qmv(ticks);
        }
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("%s: %d failure(s)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
