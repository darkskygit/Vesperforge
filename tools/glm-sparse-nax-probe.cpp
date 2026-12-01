#include "../native/glm_sparse_nax.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {
namespace mx = mlx::core;
using vf::Array;
constexpr int heads = vf::glm_sparse_nax::q_heads;
constexpr int rank = vf::glm_sparse_nax::latent_width;
constexpr int slots = 2051;

Array values(const mx::Shape& shape, float amplitude) {
    size_t size = 1;
    for (const auto dim : shape) {
        size *= dim;
    }
    std::vector<float> data(size);
    for (size_t i=0; i<data.size(); ++i) {
        data[i] = amplitude * static_cast<float>(static_cast<int>((i * 73 + i / 29) % 257) - 128);
    }
    return mx::astype(Array(data.data(), shape, mx::float32), mx::bfloat16);
}

Array portable(const Array& query, const Array& latent, const Array& ids, int past) {
    const int rows = query.shape(1);
    auto end = mx::expand_dims(mx::arange(past,past+rows,mx::int32),1);
    auto valid = (ids >= 0) & (ids <= end) & (ids < latent.shape(0));
    auto safe = mx::where(valid,ids,Array(0));
    auto kv = mx::expand_dims(mx::take(latent,safe,0),1);
    auto mask = mx::reshape(valid,{rows,1,1,slots});
    auto q = mx::expand_dims(mx::transpose(query,{1,0,2}),2);
    auto out = mx::fast::scaled_dot_product_attention(q,kv,kv,0.0625f,-1,"",mask);
    return mx::transpose(mx::squeeze(out,2),{1,0,2});
}

bool compare(const char* name, int keys, int rows, int past, bool exact) {
    auto query = values({heads,rows,rank},0.00390625f);
    auto latent = values({keys,rank},0.001953125f);
    std::vector<int32_t> indices(rows*slots,-1);
    for (int row=0; row<rows; ++row) {
        auto* ids = indices.data() + row * slots;
        if (exact) {
            // The only causal key follows empty tiles. The other stored key is in the future.
            ids[0] = past+rows;
            ids[slots-1] = past+row;
        } else {
            for (int i=0; i<2048; ++i) {
                ids[i] = (i*251 + row*19) % (past+row+1);
            }
            ids[127] = -1;
            ids[2048] = past+rows;
            ids[2050] = past+row;
        }
    }
    Array selected(indices.data(),{rows,slots},mx::int32);
    auto stock = portable(query,latent,selected,past);
    auto fused = vf::glm_sparse_nax::attention(query,latent,selected,past,0.0625f);
    auto delta = mx::astype(fused,mx::float32) - mx::astype(stock,mx::float32);
    const float max_error = mx::max(mx::abs(delta)).item<float>();
    const float rms = std::sqrt(mx::mean(mx::square(delta)).item<float>());
    auto same = mx::equal(mx::view(stock,mx::uint16),mx::view(fused,mx::uint16));
    auto differences = mx::sum(mx::astype(mx::logical_not(same),mx::int32)).item<int>();
    std::cout << "{\"case\":\"" << name << "\",\"rows\":" << rows
              << ",\"keys\":" << keys << ",\"differences\":" << differences
              << ",\"max_abs\":" << max_error << ",\"rms\":" << rms << "}\n";
    return std::isfinite(max_error) && std::isfinite(rms) && (!exact || differences == 0);
}
}

int main() {
    if (!mx::metal::is_nax_available()) {
        std::cerr << "GLM indexed MLA probe requires a NAX device\n";
        return 2;
    }
    mx::set_default_device(mx::Device::gpu);
    bool tail = compare("tail_after_empty_tiles",3072,9,2048,true);
    bool full = compare("mixed_2051_slots",7429,17,7168,false);
    return tail && full ? 0 : 1;
}
