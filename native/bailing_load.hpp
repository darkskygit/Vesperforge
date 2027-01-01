#pragma once

#include "bailing.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string_view>

namespace vf::bailing {

struct NativeConfig {
    int32_t vocab_size, hidden_size, num_hidden_layers, num_nextn_layers;
    int32_t layer_group_size, first_k_dense_replace, num_heads, head_dim;
    int32_t dense_inter_size, moe_inter_size, shared_inter_size, num_experts;
    int32_t top_k, n_group, topk_group, num_shared_experts;
    int32_t q_lora_rank, kv_lora_rank, qk_nope_dim, qk_rope_dim, v_head_dim;
    int32_t short_conv_kernel_size, max_position_embeddings, original_max_position_embeddings;
    float routed_scaling_factor, kda_lower_bound, rms_norm_eps, rope_theta;
    float yarn_factor, yarn_mscale, yarn_mscale_all_dim;
    const float* routed_limits;
    size_t routed_count;
    const float* shared_limits;
    size_t shared_count;
    uint32_t q3_draft_head;
    int32_t mrope_section[3];
    uint32_t tie_word_embeddings;

    BailingModel::LoadConfig config() const {
        BailingV3Config c{
            .vocab_size = vocab_size, .hidden_size = hidden_size,
            .num_hidden_layers = num_hidden_layers, .num_nextn_layers = num_nextn_layers,
            .layer_group_size = layer_group_size, .first_k_dense_replace = first_k_dense_replace,
            .num_heads = num_heads, .head_dim = head_dim,
            .dense_inter_size = dense_inter_size, .moe_inter_size = moe_inter_size,
            .num_experts = num_experts, .top_k = top_k, .n_group = n_group, .topk_group = topk_group,
            .routed_scaling_factor = routed_scaling_factor, .num_shared_experts = num_shared_experts,
            .q_lora_rank = q_lora_rank ? std::optional<int>{q_lora_rank} : std::nullopt,
            .kv_lora_rank = kv_lora_rank, .qk_nope_dim = qk_nope_dim, .qk_rope_dim = qk_rope_dim,
            .v_head_dim = v_head_dim, .short_conv_kernel_size = short_conv_kernel_size,
            .kda_lower_bound = kda_lower_bound, .rms_norm_eps = rms_norm_eps,
            .rope_theta = rope_theta, .max_position_embeddings = max_position_embeddings,
            .original_max_position_embeddings = original_max_position_embeddings,
            .yarn_factor = yarn_factor, .yarn_mscale = yarn_mscale, .yarn_mscale_all_dim = yarn_mscale_all_dim,
            .routed_swiglu_limits = {}, .shared_swiglu_limits = {},
        };
        if (mrope_section[0] > 0 || mrope_section[1] > 0 || mrope_section[2] > 0) {
            c.mrope_section = {mrope_section[0], mrope_section[1], mrope_section[2]};
        }
        if (routed_count) c.routed_swiglu_limits.assign(routed_limits, routed_limits + routed_count);
        if (shared_count) c.shared_swiglu_limits.assign(shared_limits, shared_limits + shared_count);
        return {std::move(c), q3_draft_head != 0, tie_word_embeddings != 0};
    }
};

struct TensorView {
    const void* data;
    size_t bytes;
    const int32_t* dims;
    size_t rank;
    uint32_t dtype;

    Array copy() const {
        mx::Dtype type = mx::float32;
        switch (dtype) {
            case 0: type = mx::bfloat16; break;
            case 1: break;
            case 2: type = mx::uint8; break;
            case 3: type = mx::uint32; break;
            case 4: type = mx::float16; break;
            default: throw std::invalid_argument("invalid Bailing tensor dtype");
        }
        if (!data || !dims || rank == 0 || rank > 4) {
            throw std::invalid_argument("invalid Bailing tensor data");
        }
        size_t size = type.size();
        for (size_t i = 0; i < rank; ++i) {
            if (dims[i] <= 0 || size > bytes / static_cast<size_t>(dims[i])) {
                throw std::invalid_argument("invalid Bailing tensor shape");
            }
            size *= dims[i];
        }
        if (size != bytes) throw std::invalid_argument("invalid Bailing tensor size");
        Array out(mx::allocator::malloc(bytes), mx::Shape(dims, dims + rank), type);
        std::memcpy(out.data<uint8_t>(), data, bytes);
        return out;
    }
};

inline void initialize_weights(BailingModel& model) {
    const auto& cfg = model.config;
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        auto& layer = model.layers[i];
        if (cfg.is_mla_layer(i)) layer.mla.emplace();
        else layer.kda.emplace();
        if (cfg.is_moe_layer(i)) layer.moe.emplace();
        else layer.dense_mlp.emplace();
    }
    if (cfg.num_nextn_layers) model.mtp.emplace();
}

template <typename Visit>
void visit_top(BailingModel& model, const Visit& slot) {
    const auto& c = model.config;
    if (!model.streamed_embed) {
        slot("word_embeddings.weight", model.word_embeddings, {c.vocab_size, c.hidden_size});
    }
    slot("norm.weight", model.final_norm, {c.hidden_size});
}

template <typename Visit>
void visit_layer(BailingModel& model, int index, int shared_size, const Visit& slot) {
    const auto& c = model.config;
    const int d = c.hidden_size;
    const auto visit_mla = [&](MlaLayerWeights& w) {
        const int q = c.num_heads * c.qk_head_dim();
        if (c.q_lora_rank) {
            slot("attention.q_a_proj.weight", w.q_a_proj, {*c.q_lora_rank, d});
            slot("attention.q_a_layernorm.weight", w.q_a_layernorm, {*c.q_lora_rank});
            slot("attention.q_b_proj.weight", w.q_b_proj, {q, *c.q_lora_rank});
        } else {
            slot("attention.q_proj.weight", w.q_proj, {q, d});
        }
        slot("attention.kv_a_proj_with_mqa.weight", w.kv_a_proj_with_mqa, {c.latent_dim(), d});
        slot("attention.kv_a_layernorm.weight", w.kv_a_layernorm, {c.kv_lora_rank});
        slot("attention.kv_b_proj.weight", w.kv_b_proj,
             {c.num_heads * (c.qk_nope_dim + c.v_head_dim), c.kv_lora_rank});
        slot("attention.g_proj.weight", w.g_proj, {c.num_heads, d});
        slot("attention.dense.weight", w.dense, {d, c.num_heads * c.v_head_dim});
    };
    const auto visit_moe = [&](MoeLayerWeights& w) {
        slot("mlp.gate.weight", w.gate, {c.num_experts, d});
        slot("mlp.gate.expert_bias", w.expert_bias, {c.num_experts});
        slot("mlp.shared_experts.gate_proj.weight", w.shared_gate, {shared_size, d});
        slot("mlp.shared_experts.up_proj.weight", w.shared_up, {shared_size, d});
        slot("mlp.shared_experts.down_proj.weight", w.shared_down, {d, shared_size});
    };
    if (model.mtp && index == c.num_hidden_layers) {
        auto& w = *model.mtp;
        slot("enorm.weight", w.enorm, {d});
        slot("hnorm.weight", w.hnorm, {d});
        slot("eh_proj.weight", w.eh_proj, {d, 2 * d});
        slot("final_layernorm.weight", w.final_layernorm, {d});
        slot("input_layernorm.weight", w.input_layernorm, {d});
        slot("post_attention_layernorm.weight", w.post_attention_layernorm, {d});
        visit_mla(w.mla);
        visit_moe(w.moe);
        return;
    }
    auto& w = model.layers.at(index);
    slot("input_layernorm.weight", w.input_layernorm, {d});
    slot("post_attention_layernorm.weight", w.post_attention_layernorm, {d});
    if (w.mla) {
        visit_mla(*w.mla);
    } else {
        auto& k = *w.kda;
        const int p = c.kda_proj_dim();
        slot("attention.q_proj.weight", k.q_proj, {p, d});
        slot("attention.k_proj.weight", k.k_proj, {p, d});
        slot("attention.v_proj.weight", k.v_proj, {p, d});
        slot("attention.f_proj.weight", k.f_proj, {p, d});
        slot("attention.g_proj.weight", k.g_proj, {p, d});
        slot("attention.b_proj.weight", k.b_proj, {c.num_heads, d});
        slot("attention.o_proj.weight", k.o_proj, {d, p});
        slot("attention.q_conv1d.weight", k.q_conv1d, {p, 1, c.short_conv_kernel_size});
        slot("attention.k_conv1d.weight", k.k_conv1d, {p, 1, c.short_conv_kernel_size});
        slot("attention.v_conv1d.weight", k.v_conv1d, {p, 1, c.short_conv_kernel_size});
        slot("attention.A_log", k.a_log, {c.num_heads});
        slot("attention.dt_bias", k.dt_bias, {p});
        slot("attention.o_norm.weight", k.o_norm, {c.head_dim});
    }
    if (w.moe) {
        visit_moe(*w.moe);
    } else {
        const int n = c.dense_inter_size;
        slot("mlp.gate_proj.weight", w.dense_mlp->gate_proj, {n, d});
        slot("mlp.up_proj.weight", w.dense_mlp->up_proj, {n, d});
        slot("mlp.down_proj.weight", w.dense_mlp->down_proj, {d, n});
    }
}

inline const Array& storage(const Array& value) { return value; }
inline const Array& storage(const LinearWeight& value) { return value.weight; }
template <typename T>
const Array& storage(const std::optional<T>& value) {
    static const Array missing(0.0f);
    return value ? storage(*value) : missing;
}

inline Array unpack_tensor(Array weight, mx::Shape shape, std::string_view name, bool linear) {
    if (shape.size() == 3 && weight.ndim() == 2 && weight.shape() == mx::Shape{shape[0], shape[2]}) {
        weight = mx::reshape(weight, shape);
    }
    if (weight.shape() != shape || (weight.dtype() != mx::bfloat16 && weight.dtype() != mx::float32
                                    && !(linear && weight.dtype() == mx::uint8))) {
        throw std::invalid_argument("invalid Bailing tensor " + std::string(name));
    }
    return weight;
}

inline void assign_tensor(Array& dst, Array value, const TensorView* scales) {
    if (scales) throw std::invalid_argument("unexpected Bailing tensor scale");
    dst = std::move(value);
}

inline void assign_tensor(LinearWeight& dst, Array value, const TensorView* scales) {
    if (value.dtype() != mx::uint8) {
        if (scales) throw std::invalid_argument("unexpected Bailing dense weight scale");
        dst = LinearWeight::make_dense(value);
        return;
    }
    if (!scales) throw std::invalid_argument("missing Bailing FP8 weight scale");
    auto scale = scales->copy();
    if (scale.shape() != mx::Shape{(value.shape(0) + 127) / 128, (value.shape(1) + 127) / 128}
        || (scale.dtype() != mx::float32 && scale.dtype() != mx::bfloat16)) {
        throw std::invalid_argument("invalid Bailing FP8 weight scale");
    }
    dst = LinearWeight::make_fp8_block(value, mx::astype(scale, mx::float32));
    mx::eval(dst.scales);
}

template <typename T>
void assign_tensor(std::optional<T>& dst, Array value, const TensorView* scales) {
    if constexpr (std::is_same_v<T, Array>) {
        if (scales) throw std::invalid_argument("unexpected Bailing tensor scale");
        dst.emplace(std::move(value));
    } else {
        assign_tensor(dst.emplace(), std::move(value), scales);
    }
}

template <typename T>
inline constexpr bool linear_slot = std::is_same_v<T, LinearWeight>
                                    || std::is_same_v<T, std::optional<LinearWeight>>;

inline size_t lm_head_sample_size(int k) {
    return std::min<size_t>(4 * size_t(k) * sizeof(uint16_t), 4096);
}

inline LinearWeight make_q3_draft_head(const LinearWeight& head);

inline void load_lm_head(BailingModel& model, const TensorView& tensor, const TensorView* scales) {
    constexpr std::string_view name = "lm_head.weight";
    auto* stock = std::get_if<LinearWeight>(&model.lm_head);
    if (!stock || stock->weight.ndim() != 0) {
        throw std::invalid_argument("duplicate Bailing tensor lm_head.weight");
    }

    // TensorView::copy gives the head independent storage, even when the input file shares bytes.
    auto value = unpack_tensor(tensor.copy(), {model.config.vocab_size, model.config.hidden_size}, name, true);
    if (!model.tie_word_embeddings && !scales && dsv41::packed_head::vocabulary_packing_enabled()) {
        if (auto packed = dsv41::packed_head::pack(value)) {
            const auto* bytes = value.data<uint8_t>();
            const size_t sample_size = lm_head_sample_size(packed->k);
            std::vector<uint8_t> sample(bytes, bytes + sample_size);
            if (model.build_q3_draft_head && model.mtp) {
                model.draft_lm_head = make_q3_draft_head(LinearWeight::make_dense(value));
            }
            model.lm_head = PackedLmHead{std::move(*packed), std::move(sample)};
            return;
        }
    }
    assign_tensor(*stock, std::move(value), scales);
}

inline void load_tensor(BailingModel& model, int layer, int shared_size, std::string_view name,
                        const TensorView& tensor, const TensorView* scales) {
    if (layer == -1 && name == "word_embeddings.weight" && model.streamed_embed) {
        throw std::invalid_argument("duplicate streamed Bailing tensor word_embeddings.weight");
    }
    if (layer == -1 && name == "lm_head.weight") {
        load_lm_head(model, tensor, scales);
        return;
    }
    bool found = false;
    const auto assign = [&](std::string_view key, auto& value, mx::Shape shape) {
        if (key != name) return;
        if (storage(value).ndim() != 0) {
            throw std::invalid_argument("duplicate Bailing tensor " + std::string(name));
        }
        using T = std::remove_reference_t<decltype(value)>;
        assign_tensor(value, unpack_tensor(tensor.copy(), shape, name, linear_slot<T>), scales);
        found = true;
    };
    if (layer == -1) visit_top(model, assign);
    else visit_layer(model, layer, shared_size, assign);
    if (!found) throw std::invalid_argument("unknown Bailing tensor " + std::string(name));
}

inline MoeLayerWeights& moe_at(BailingModel& model, int index) {
    if (model.mtp && index == model.config.num_hidden_layers) return model.mtp->moe;
    return model.layers.at(index).moe.value();
}

inline void load_expert_bank(BailingModel& model, int layer, int projection, int bits,
                             const TensorView& weight, const TensorView& scales,
                             const TensorView* biases) {
    auto& moe = moe_at(model, layer);
    const auto& c = model.config;
    ExpertBank3D* banks[] = {&moe.gate_bank, &moe.up_bank, &moe.down_bank};
    if (projection < 0 || projection >= 3 || banks[projection]->num_experts) {
        throw std::invalid_argument("invalid or duplicate Bailing expert bank");
    }
    const int rows = projection == 2 ? c.hidden_size : c.moe_inter_size;
    const int cols = projection == 2 ? c.moe_inter_size : c.hidden_size;
    auto w = weight.copy();
    auto s = scales.copy();
    if (bits == 0 && !biases && w.dtype() == mx::uint8 && s.dtype() == mx::float32 &&
        w.shape() == mx::Shape{c.num_experts, rows, cols} &&
        s.shape() == mx::Shape{c.num_experts, (rows + 127) / 128, (cols + 127) / 128}) {
        *banks[projection] = ExpertBank3D::make_fp8_block(w, s);
        return;
    }
    if (biases && (bits == 2 || bits == 3 || bits == 4 || bits == 6 || bits == 8) && cols % 64 == 0) {
        auto b = biases->copy();
        if (w.dtype() == mx::uint32 && w.shape() == mx::Shape{c.num_experts, rows, cols / 32 * bits} &&
            (s.dtype() == mx::bfloat16 || s.dtype() == mx::float32 || s.dtype() == mx::float16) && b.dtype() == s.dtype() &&
            s.shape() == mx::Shape{c.num_experts, rows, cols / 64} && b.shape() == s.shape()) {
            *banks[projection] = ExpertBank3D::make_affine(w, s, b, bits, 64);
            return;
        }
    }
    throw std::invalid_argument("invalid Bailing expert bank layout");
}

struct Q3DraftBuilder {
    static constexpr int group = 64, bits = 3;
    Array weight;
    Array scales;
    Array biases;
    int tile;

    static Q3DraftBuilder init(int rows, int k) {
        const auto allocate = [rows](int width, mx::Dtype dtype) {
            return Array(mx::allocator::malloc(size_t(rows) * width * dtype.size()), {rows, width}, dtype);
        };
        return {allocate(k / 32 * bits, mx::uint32), allocate(k / group, mx::bfloat16),
                allocate(k / group, mx::bfloat16), std::max(1, (2 * 1024 * 1024) / k)};
    }

    template <class RowSlice>
    void push_rows(int start, int rows, RowSlice slice) {
        // Each affine group is within one row, so an I/O tile may split a quantize tile.
        for (int row = start; row < start + rows;) {
            const int end = row + std::min(tile - row % tile, start + rows - row);
            auto packed = mx::quantize(Array(slice(row, end)), group, bits, "affine");
            mx::eval(packed);
            mx::synchronize();
            for (auto [dst, index] : {std::pair{&weight, 0}, {&scales, 1}, {&biases, 2}}) {
                const size_t row_bytes = size_t(dst->shape(1)) * dst->dtype().size();
                std::memcpy(dst->data<uint8_t>() + size_t(row) * row_bytes,
                            packed[index].data<uint8_t>(), packed[index].nbytes());
            }
            row = end;
        }
    }

    LinearWeight finish() const { return LinearWeight::make_affine(weight, scales, biases, bits, group); }
};

inline LinearWeight make_q3_draft_head(const LinearWeight& head) {
    auto draft = Q3DraftBuilder::init(head.out_dim, head.in_dim);
    draft.push_rows(0, head.out_dim, [&](int row, int end) {
        return mx::slice(head.weight, {row, 0}, {end, head.in_dim});
    });
    return draft.finish();
}

inline bool try_load_packed_lm_head(BailingModel& model, int fd, uint64_t byte_offset) {
    namespace head = dsv41::packed_head;
    const auto* stock = std::get_if<LinearWeight>(&model.lm_head);
    if (model.weights_finished || !stock || stock->weight.ndim() != 0) {
        throw std::invalid_argument("Bailing model cannot accept another lm_head.weight");
    }
    const auto [n, k] = std::pair{model.config.vocab_size, model.config.hidden_size};
    if (model.tie_word_embeddings || !head::vocabulary_packing_enabled() ||
        !head::enabled() || !head::eligible_geometry(n, k)) return false;
    const bool build_draft = model.build_q3_draft_head && model.mtp;
    std::vector<uint8_t> sample;
    std::optional<Q3DraftBuilder> draft;
    auto packed = head::pack_from_fd(fd, byte_offset, n, k, "lm_head.weight",
        [&](int start, int, const uint16_t* tile) {
            if (start == 0) {
                const auto* bytes = reinterpret_cast<const uint8_t*>(tile);
                sample.assign(bytes, bytes + lm_head_sample_size(k));
            }
        },
        [&](int start, int rows, const uint16_t* tile) {
            if (!build_draft) return;
            if (!draft) draft.emplace(Q3DraftBuilder::init(n, k));
            draft->push_rows(start, rows, [&](int row, int end) {
                return mx::view(Array(tile + size_t(row - start) * k, {end - row, k}, mx::uint16),
                                mx::bfloat16);
            });
            mx::clear_cache();
        });
    if (packed) {
        if (draft) model.draft_lm_head = draft->finish();
        model.lm_head = PackedLmHead{std::move(*packed), std::move(sample)};
        return true;
    }

    // Admission already accounts for the resident dense head and bounded read scratch.
    draft.reset();
    mx::clear_cache();
    const size_t row_bytes = size_t(k) * sizeof(uint16_t);
    if (byte_offset > SIZE_MAX - size_t(n) * row_bytes) {
        throw std::invalid_argument("Bailing head offset overflow");
    }
    PinnedFdReader reader(fd, "lm_head.weight", /*force_nocache=*/true);
    Array dense(mx::allocator::malloc(size_t(n) * row_bytes), {n, k}, mx::bfloat16);
    auto* dest = reinterpret_cast<char*>(dense.data<uint16_t>());
    for (int row = 0; row < n; row += head::kPackTileRows) {
        const size_t start = size_t(row) * row_bytes;
        reader.read(dest + start, std::min(head::kPackTileRows, n - row) * row_bytes, byte_offset + start);
    }
    model.lm_head = LinearWeight::make_dense(std::move(dense));
    return true;
}

inline void finish_weights(BailingModel& model, int shared_size) {
    if (model.weights_finished) return;
    model.validate();
    const auto require = [](std::string_view name, const auto& value, const mx::Shape& shape) {
        if (storage(value).shape() != shape) {
            throw std::invalid_argument("missing Bailing tensor " + std::string(name));
        }
    };
    const auto& src = model.streamed_embed ? model.streamed_embed : model.streamed_embed_standby;
    if (src && (model.tie_word_embeddings || src.vocab_size != model.config.vocab_size ||
                src.hidden_size != model.config.hidden_size || src.bits != 0 || src.f16_data ||
                src.gguf_encoding != UINT32_MAX)) {
        throw std::invalid_argument("invalid streamed Bailing embedding");
    }
    visit_top(model, require);
    const auto* stock_head = std::get_if<LinearWeight>(&model.lm_head);
    if (stock_head) require("lm_head.weight", *stock_head, {model.config.vocab_size, model.config.hidden_size});
    for (int i = 0; i < model.config.total_layers(); ++i) {
        visit_layer(model, i, shared_size, require);
        if (model.config.is_moe_layer(i)) {
            const auto& moe = moe_at(model, i);
            if (!moe.gate_bank.num_experts || !moe.up_bank.num_experts || !moe.down_bank.num_experts) {
                throw std::invalid_argument("missing Bailing expert bank");
            }
        }
    }
    const auto pack_mla = [](MlaLayerWeights& m, bool keep_kv_view) {
        LinearWeight* q_ptr = m.q_a_proj ? &*m.q_a_proj : (m.q_proj ? &*m.q_proj : nullptr);
        if (!q_ptr) return;
        const int q_dim = q_ptr->out_dim;
        const int kv_dim = m.kv_a_proj_with_mqa.out_dim;
        pack_fp8_parts(m.packed_qkv, std::array{q_ptr, &m.kv_a_proj_with_mqa}, false);
        if (keep_kv_view && m.packed_qkv.out_dim == q_dim + kv_dim && q_dim % kFp8BlockSize == 0) {
            m.kv_a_proj_with_mqa = fp8_part_view(m.packed_qkv, q_dim, q_dim + kv_dim);
            mx::eval(m.kv_a_proj_with_mqa.weight, m.kv_a_proj_with_mqa.scales);
        }
    };
    for (size_t i = 0; i < model.layers.size(); ++i) {
        auto& layer = model.layers[i];
        if (layer.kda) {
            auto& w = *layer.kda;
            pack_fp8_parts(w.qkvfg_proj, std::array{&w.q_proj, &w.k_proj, &w.v_proj, &w.f_proj, &w.g_proj});
        }
        if (layer.mla) {
            pack_mla(*layer.mla, false);
        }
        if (layer.dense_mlp) {
            auto& w = *layer.dense_mlp;
            pack_fp8_parts(layer.packed_dense_gate_up, std::array{&w.gate_proj, &w.up_proj});
        }
        if (layer.moe) {
            auto& w = *layer.moe;
            pack_fp8_parts(w.shared_gate_up, std::array{&w.shared_gate, &w.shared_up});
        }
        if ((i + 1) % 4 == 0) {
            mx::synchronize();
            mx::clear_cache();
        }
    }
    if (model.mtp) {
        pack_mla(model.mtp->mla, true);
        auto& w = model.mtp->moe;
        pack_fp8_parts(w.shared_gate_up, std::array{&w.shared_gate, &w.shared_up});
    }
    if (model.build_q3_draft_head && model.mtp && stock_head && stock_head->format == WeightFormat::dense &&
        stock_head->weight.dtype() == mx::bfloat16 && stock_head->in_dim % 64 == 0) {
        model.draft_lm_head = make_q3_draft_head(*stock_head);
    }
    // The packed head is available only after loading checkpoint weights.
    if (!stock_head && mx::default_device() == mx::Device::gpu && !skip_bailing_decode_prewarm()) {
        try {
            for (int rows : {1, 2, 4, 5, 8, 12, 16, 24, 32}) {
                auto x = mx::zeros({rows, model.config.hidden_size}, mx::bfloat16);
                mx::eval(head_project(x, model.lm_head, true));
            }
            if (mx::metal::is_nax_available()) {
                auto x = mx::zeros({16, model.config.hidden_size}, mx::bfloat16);
                mx::eval(head_project(x, model.lm_head, false));
            }
            mx::synchronize();
        } catch (const std::exception& error) {
            std::fprintf(stderr, "vesperforge: Bailing packed head prewarm failed: %s\n", error.what());
        }
    }
    mx::synchronize();
    mx::clear_cache();
    model.weights_finished = true;
}

}  // namespace vf::bailing
