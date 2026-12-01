// GLM NextN 2-row MTP device verify_readout 0-ULP parity test.
//
// Build:
//   c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" tests/native_glm_verify_readout.cpp \
//     -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o target/native_glm_verify_readout

#include "text_readout.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace mx = mlx::core;

namespace {

int failures = 0;

void check(bool ok, const std::string& label) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", label.c_str());
    failures += !ok;
}

uint32_t host_pick(const float* row, int vocab, bool* all_finite) {
    *all_finite = std::all_of(row, row + vocab, [](float v) { return std::isfinite(v); });
    return static_cast<uint32_t>(std::max_element(row, row + vocab) - row);
}

void test_glm_verify_readout() {
    constexpr int vocab = 154880;
    constexpr int lanes = 2;

    for (auto dtype : {mx::bfloat16, mx::float16, mx::float32}) {
        auto base = mx::random::normal({lanes, vocab}, mx::float32, 0.0f, 3.0f, mx::random::key(42));
        auto typed = mx::astype(base, dtype);
        auto fp32_copy = mx::astype(typed, mx::float32);
        auto dev_out = vf::verify_readout(typed);
        mx::eval(fp32_copy, dev_out);

        const float* host_ptr = fp32_copy.data<float>();
        const uint32_t* dev_ptr = dev_out.data<uint32_t>();
        bool f0 = false, f1 = false;
        const uint32_t exp0 = host_pick(host_ptr, vocab, &f0);
        const uint32_t exp1 = host_pick(host_ptr + vocab, vocab, &f1);
        check(f0 && f1 && dev_ptr[0] == 1 && dev_ptr[2] == 1 &&
                  dev_ptr[1] == exp0 && dev_ptr[3] == exp1,
              "glm_readout_random_" + std::to_string(static_cast<int>(dtype.val())));

        std::vector<float> buf(lanes * vocab, -5.0f);
        buf[17] = 7.0f;
        buf[vocab - 1] = 7.0f;
        buf[vocab + 2419] = 9.0f;
        buf[vocab + 2420] = 9.0f;
        buf[2 * vocab - 1] = 9.0f;
        auto ties = mx::astype(mx::array(buf.data(), {lanes, vocab}), dtype);
        auto ties_out = vf::verify_readout(ties);
        mx::eval(ties_out);
        const uint32_t* tw = ties_out.data<uint32_t>();
        check(tw[0] == 1 && tw[1] == 17 && tw[2] == 1 && tw[3] == 2419,
              "glm_readout_ties_" + std::to_string(static_cast<int>(dtype.val())));

        std::vector<float> zeros(lanes * vocab, -1.0f);
        zeros[5] = -0.0f;
        zeros[5000] = 0.0f;
        zeros[vocab + 1] = 0.0f;
        zeros[vocab + 2] = -0.0f;
        auto z_arr = mx::astype(mx::array(zeros.data(), {lanes, vocab}), dtype);
        auto z_out = vf::verify_readout(z_arr);
        mx::eval(z_out);
        const uint32_t* zw = z_out.data<uint32_t>();
        check(zw[0] == 1 && zw[1] == 5 && zw[2] == 1 && zw[3] == 1,
              "glm_readout_signed_zero_" + std::to_string(static_cast<int>(dtype.val())));

        bool bad_ok = true;
        for (float bad : {std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity(),
                          -std::numeric_limits<float>::infinity()}) {
            for (int bad_row : {0, 1}) {
                for (int bad_col : {0, vocab / 2, vocab - 1}) {
                    std::vector<float> v(lanes * vocab, -2.0f);
                    v[10] = 3.0f;
                    v[vocab + 20] = 4.0f;
                    v[bad_row * vocab + bad_col] = bad;
                    auto arr = mx::astype(mx::array(v.data(), {lanes, vocab}), dtype);
                    auto out = vf::verify_readout(arr);
                    mx::eval(out);
                    const uint32_t* w = out.data<uint32_t>();
                    const bool ok = (bad_row == 0) ? (w[0] == 0 && w[2] == 1 && w[3] == 20)
                                                   : (w[0] == 1 && w[1] == 10 && w[2] == 0);
                    bad_ok &= ok;
                }
            }
        }
        check(bad_ok, "glm_readout_nonfinite_boundaries_" + std::to_string(static_cast<int>(dtype.val())));
    }
}

} // namespace

int main() {
    if (mx::default_device() != mx::Device::gpu) {
        std::printf("SKIP needs a Metal GPU\n");
        return 0;
    }
    test_glm_verify_readout();
    std::printf("SUMMARY: failures=%d\n", failures);
    return failures == 0 ? 0 : 1;
}
