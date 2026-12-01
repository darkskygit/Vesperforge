#include "../native/glm53.hpp"

#include <cmath>
#include <iostream>
#include <vector>

namespace {
namespace mx = mlx::core;
using vf::Array;
using namespace vf::glm53;

Array bf16(const std::vector<float>& values, const mx::Shape& shape) {
    return mx::astype(Array(values.data(),shape,mx::float32),mx::bfloat16);
}

int mismatches(const Array& a, const Array& b) {
    return mx::sum(mx::astype(mx::logical_not(mx::equal(a,b)),mx::int32)).item<int>();
}

bool selection(int rows, int pools, int omitted_pools, bool mixed) {
    const int past = pools*pool_width - omitted_pools*pool_width - rows;
    const int context = pools*pool_width;
    std::vector<float> q(rows*index_heads*index_dim);
    std::vector<float> w(rows*index_heads);
    std::vector<float> k(pools*index_dim);
    if (mixed) {
        for (size_t i = 0; i < q.size(); ++i) {
            q[i] = float(int((i*83 + i/19) % 113) - 56) / 128.0f;
        }
        for (size_t i = 0; i < k.size(); ++i) {
            k[i] = float(int((i*39 + i/17) % 107) - 53) / 128.0f;
        }
        for (size_t i = 0; i < w.size(); ++i) {
            w[i] = float(int((i*43 + i/37) % 61) - 30) / 64.0f;
        }
    } else {
        for (int r = 0; r < rows; ++r) {
            q[r*index_heads*index_dim] = 1.0f;
            q[r*index_heads*index_dim+1] = 1.0f/256.0f;
            w[r*index_heads] = 1.0f;
        }
        for (int p = 0; p < pools; ++p) {
            k[p*index_dim] = float(p % 128);
            k[p*index_dim+1] = float(p / 128);
        }
    }
    auto query = bf16(q,{rows,index_heads,index_dim});
    auto weights = bf16(w,{rows,index_heads});
    auto bank = bf16(k,{pools,index_dim});
    if (!vf::glm_sparse_nax::supports_long_selector(query,weights,bank)) {
        return false;
    }
    auto actual = select_long_nax(query,weights,bank,past,context);
    std::vector<Array> tiles;
    auto float_bank = fp32(bank);
    for (int start = 0; start < rows; start += 8) {
        const int end = std::min(rows,start + 8);
        auto tile = mx::slice(query,{start,0,0},{end,index_heads,index_dim});
        auto expected = select(tile,row_slice(weights,start,end),float_bank,
                               past+start,end-start,context);
        mx::eval(expected);
        tiles.push_back(std::move(expected));
    }
    auto reference = mx::concatenate(tiles,0);
    const int diff = mismatches(actual,reference);
    auto end = mx::arange(past+1,past+rows+1,mx::int32);
    auto expanded_end = mx::expand_dims(end,1);
    const int invalid = mx::sum(mx::astype((actual < -1) | (actual >= expanded_end),mx::int32)).item<int>();
    const auto picked = columns(actual,0,2048);
    const auto bad_valid = mx::sum(mx::astype((picked < 0) |
        (picked >= mx::expand_dims(mx::floor_divide(end,Array(pool_width)) * pool_width,1)),mx::int32)).item<int>();
    const int unsorted = mx::sum(mx::astype(columns(picked,1,2048) <= columns(picked,0,2047),mx::int32)).item<int>();
    const auto tail = columns(actual,2048,2051);
    auto expected_tail = mx::expand_dims(mx::floor_divide(end,Array(pool_width))*pool_width,1)
        + mx::arange(pool_width-1,mx::int32);
    expected_tail = mx::where(expected_tail < expanded_end,expected_tail,Array(-1));
    const int wrong_tail = mismatches(tail,expected_tail);
    float max_score_error = 0.0f;
    float ref_max_score = 0.0f;
    if (mixed) {
        auto actual_scores = vf::glm_sparse_nax::long_negative_scores(query,weights,bank,past,pool_width);
        auto head_dot = mx::matmul(mx::transpose(fp32(query),{1,0,2}),mx::transpose(float_bank));
        auto weight = mx::expand_dims(mx::transpose(fp32(weights)),-1);
        auto reference_scores = -mx::astype(mx::sum(mx::maximum(head_dot,Array(0.0f))*weight,0),mx::bfloat16);
        auto visible = mx::arange(pools,mx::int32) < mx::expand_dims(mx::floor_divide(end,Array(pool_width)),1);
        max_score_error = mx::max(mx::where(visible,mx::abs(fp32(actual_scores)-fp32(reference_scores)),Array(0.0f))).item<float>();
        ref_max_score = mx::max(mx::where(visible,mx::abs(fp32(reference_scores)),Array(0.0f))).item<float>();
    }
    const bool scores_ok = !mixed || (std::isfinite(max_score_error) &&
        max_score_error <= std::max(1e-6f,ref_max_score/64.0f));

    std::cout << "{\"case\":\"selector\",\"rows\":" << rows << ",\"pools\":" << pools
              << ",\"mixed\":" << (mixed ? "true" : "false")
              << ",\"selected_id_differences\":" << diff << ",\"invalid\":" << invalid
              << ",\"invalid_pool_keys\":" << bad_valid << ",\"unsorted\":" << unsorted
              << ",\"wrong_tail\":" << wrong_tail << ",\"max_score_error\":" << max_score_error
              << ",\"reference_peak_score\":" << ref_max_score << "}\n";
    return invalid == 0 && bad_valid == 0 && unsorted == 0 && wrong_tail == 0 &&
        scores_ok && (mixed || diff == 0);
}

bool high_index_anchor(int context) {
    constexpr int queries = 9, slots = 2051;
    const int past = context-queries, anchor = past-3;
    auto query = mx::zeros({64,queries,512},mx::bfloat16);
    auto latent = mx::zeros({context,512},mx::bfloat16);
    latent = mx::slice_update(latent,mx::full({1,512},Array(0.5f),mx::bfloat16),
                             {anchor,0},{anchor+1,512});
    std::vector<int> indices(queries*slots,-1);
    for (int row = 0; row < queries; ++row) {
        indices[row*slots] = past+row+1;
        indices[row*slots+slots-1] = anchor;
    }
    auto selected = Array(indices.data(),{queries,slots},mx::int32);
    auto actual = vf::glm_sparse_nax::attention(query,latent,selected,past,0.0625f);
    auto expected = mx::full({64,queries,512},Array(0.5f),mx::bfloat16);
    const int diff = mismatches(actual,expected);
    std::cout << "{\"case\":\"high_index_anchor\",\"context\":" << context
              << ",\"different_values\":" << diff << "}\n";
    return diff == 0;
}
}  // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    bool passed = selection(33,2049,4,false);
    passed = selection(17,16384,1,false) && passed;
    passed = selection(17,51200,2,false) && passed;
    passed = selection(17,65536,1,false) && passed;
    passed = selection(17,51200,1,true) && passed;
    passed = high_index_anchor(65561) && passed;
    passed = high_index_anchor(204801) && passed;
    return passed ? 0 : 1;
}
