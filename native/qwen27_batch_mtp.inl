// Verify consecutive pairs from independent sessions with shared trunk projections.
void verify_qwen27_mtp_lanes(std::span<const MtpLane> lanes, std::span<MtpStep> results,
                            float* probabilities) {
    constexpr size_t max_lanes = 4;
    const size_t width = lanes.size();
    if (width == 0 || width > max_lanes || results.size() != width || !lanes.front().session) {
        throw std::invalid_argument("Qwen27 MTP batch requires 1 to 4 drafted sessions");
    }
    const auto& model = lanes.front().session->model;
    if (!model.dense_27b || mx::default_device() != mx::Device::gpu) {
        throw std::invalid_argument("MTP verification requires Dense Qwen on GPU");
    }
    const auto& w = model.weights;
    const auto embed_vocab = static_cast<uint32_t>(
        w.get(std::string(embedding_name) + ".weight").shape(0));
    std::array<uint32_t, 2 * max_lanes> ids{};
    std::array<int32_t, 6 * max_lanes> position_rows{};
    for (size_t n = 0; n < width; ++n) {
        const auto& lane = lanes[n];
        if (lane.max_rows < 2) {
            throw std::invalid_argument("Qwen27 MTP verification needs room for two rows");
        }
        if (!lane.session || &lane.session->model != &model ||
            std::any_of(lanes.begin(), lanes.begin() + n,
                        [&](const MtpLane& earlier) { return earlier.session == lane.session; })) {
            throw std::invalid_argument("invalid or repeated Qwen27 MTP batch session");
        }
        const auto& head = lane.session->mtp;
        if (!head || !head->valid || !head->pending || !head->consumed) {
            throw std::logic_error("MTP verification needs a drafted session");
        }
        if (lane.position < 0 || lane.position == INT32_MAX ||
            head->pending_position != lane.position - 1) {
            throw std::invalid_argument("MTP verification position does not follow the head");
        }
        if (lane.tok0 >= embed_vocab || lane.draft1 >= embed_vocab) {
            throw std::invalid_argument("MTP verification token exceeds the vocabulary");
        }
        ids[2 * n] = lane.tok0;
        ids[2 * n + 1] = lane.draft1;
        if (width > 1) {
            const auto p = lane.position;
            const size_t base = 6 * n;
            position_rows[base] = p;
            position_rows[base + 1] = p;
            position_rows[base + 2] = p;
            position_rows[base + 3] = p + 1;
            position_rows[base + 4] = p + 1;
            position_rows[base + 5] = p + 1;
        }
    }
    const size_t layers = model.layers.size();
    std::vector<transaction::DenseMark> before;
    before.reserve(layers * width);
    for (size_t i = 0; i < layers; ++i) {
        for (const auto& lane : lanes) {
            before.push_back(transaction::capture(lane.session->layers[i].dense));
        }
    }
    const auto reject = [&](size_t n) {
        auto& session = *lanes[n].session;
        for (size_t i = 0; i < layers; ++i) {
            transaction::restore(session.layers[i].dense, before[i * width + n]);
        }
        session.mtp->invalidate();
        results[n] = {{0, 0}, 0, std::numeric_limits<uint32_t>::max()};
    };
    if (width == 1) {
        const auto& lane = lanes.front();
        try {
            verify_mtp2(*lane.session, lane.tok0, lane.draft1, lane.position, results.front(), {}, probabilities);
        } catch (const NonFiniteMtpLogits&) {
            reject(0);
        }
        ++mtp_batch_steps_by_width[1];
        return;
    }

    const int rows = static_cast<int>(2 * width);
    const Array all_positions(position_rows.data(), mx::Shape{rows, 3}, mx::int32);
    auto x = embedding(w, {ids.data(), 2 * width}, {}, embedding_name, model.stream_count());
    if (x.dtype() != mx::bfloat16) {
        throw std::runtime_error("MTP verification requires BF16 activations");
    }

    struct Savepoint {
        std::optional<Array> conv_tail;
        std::optional<Array> recurrent;
        int length = 0;
    };
    std::vector<Savepoint> saved(layers * width);
    constexpr int eval_group = 8;
    const int max_past = std::ranges::max_element(lanes, {}, &MtpLane::position)->position;
    qwen35::DecodeEvaluation pending(eval_group, layers, 2 * width,
                                    qwen27_verify_fence(layers, width, 2, max_past));
    const bool fused_gdn = gdn::decode_enabled();
    const bool fuse_cross = qwen35::decode_cross_norm_enabled();
    std::optional<Array> pre_norm;
    for (size_t i = 0; i < layers; ++i) {
        const auto& layer = model.layers[i];
        const Array* next_norm_w = fuse_cross
            ? &w.get(i + 1 < layers ? model.layers[i + 1].prefix + ".input_layernorm.weight"
                                    : qwen35::norm_name)
            : nullptr;
        auto step_out = qwen35::block_with_attention_fused(w, layer.prefix, x, [&](const Array& input) {
            std::vector<Array> states;
            states.reserve(rows);
            if (layer.linear) {
                const auto name = layer.prefix + ".linear_attn";
                const auto projected = attention_detail::delta_inputs(w, name, input, true);
                std::array<AttentionCache*, gdn_multistep::max_split_lanes> caches{};
                if (width <= caches.size()) {
                    for (size_t n = 0; n < width; ++n) {
                        caches[n] = &lanes[n].session->layers[i].dense.delta;
                    }
                    if (auto out = attention_detail::delta_state_rows(
                            w, name, projected, {caches.data(), width}, 2,
                            attention_detail::DeltaVariant::DenseQwen, fused_gdn,
                            [&](int n, int, const AttentionCache& row0) {
                                auto& mark = saved[i * width + n];
                                mark.conv_tail = row0.conv_tail;
                                mark.recurrent = row0.recurrent;
                            })) {
                        return w.linear(*out, name + ".out_proj", true);
                    }
                }
                for (size_t n = 0; n < width; ++n) {
                    auto& cache = lanes[n].session->layers[i].dense;
                    auto& mark = saved[i * width + n];
                    const int row = static_cast<int>(2 * n);
                    states.push_back(attention_detail::delta_state(
                        w, name, projected.lane(row), cache.delta,
                        attention_detail::DeltaVariant::DenseQwen, fused_gdn));
                    mark.conv_tail = cache.delta.conv_tail;
                    mark.recurrent = cache.delta.recurrent;
                    pending.keep(*mark.conv_tail);
                    pending.keep(*mark.recurrent);
                    states.push_back(attention_detail::delta_state(
                        w, name, projected.lane(row + 1), cache.delta,
                        attention_detail::DeltaVariant::DenseQwen, fused_gdn));
                }
                return w.linear(mx::concatenate(std::move(states), 0), name + ".out_proj", true);
            }
            const auto name = layer.prefix + ".self_attn";
            const auto projected = qwen35::full_inputs(w, name, input, true);
            std::array<qwen35::PairLane, max_lanes> pair_lanes{};
            for (size_t n = 0; n < width; ++n) {
                auto& session = *lanes[n].session;
                auto& cache = session.layers[i].dense;
                saved[i * width + n].length = cache.length;
                pair_lanes[n] = {&cache, session.mtp->options.causal_pair_sdpa};
            }
            auto state = qwen35::full_state_pair_batch(
                w, name, projected, all_positions, {pair_lanes.data(), width}, model.rotary);
            return w.linear(state, name + ".o_proj", true);
        }, pre_norm ? &*pre_norm : nullptr, next_norm_w, true, 1);
        x = std::move(step_out.hidden);
        pre_norm = std::move(step_out.next_norm);
        if (pre_norm && layers > eval_group && i + 1 < layers && (i + 1) % eval_group == 0) {
            pending.keep(*pre_norm);
        }
        for (const auto& lane : lanes) {
            pending.keep(lane.session->layers[i].dense);
        }
        pending.submit(i + 1, x);
    }

    auto normed = pre_norm ? std::move(*pre_norm)
                           : qwen35::norm(w, x, qwen35::norm_name);
    auto scores = w.linear(normed, head_name, true);
    const int vocab = w.projection_rows(head_name);
    if (scores.shape() != mx::Shape{rows, vocab}) {
        throw std::runtime_error("invalid MTP verification logits shape");
    }
    std::array<uint32_t, 2 * max_lanes> verified{};
    std::array<bool, 2 * max_lanes> finite{};
    if (!probabilities && host_verify_readout()) {
        auto host = mx::astype(scores, mx::float32);
        pending.finish(host);
        const auto* values = host.data<float>();
        for (int row = 0; row < rows; ++row) {
            const auto* first = values + static_cast<size_t>(row) * vocab;
            finite[row] = std::all_of(first, first + vocab, [](float value) { return std::isfinite(value); });
            if (finite[row]) {
                verified[row] = host_argmax(first, vocab);
            }
        }
    } else {
        auto readout = mtp_readout(scores, probabilities != nullptr);
        pending.finish(readout);
        ++verify_device_readouts;
        const auto* words = readout.data<uint32_t>();
        const int stride = readout.shape(1);
        for (int row = 0; row < rows; ++row) {
            finite[row] = words[stride * row] != 0;
            verified[row] = words[stride * row + 1];
            if (probabilities) {
                probabilities[(row / 2) * flash_mtp::max_verify_rows + row % 2] =
                    std::bit_cast<float>(words[stride * row + 2]);
            }
        }
    }

    std::vector<qwen27_mtp::DraftLane> drafts;
    drafts.reserve(width);
    std::vector<qwen27_mtp::DraftShortlist> next_shortlists;
    next_shortlists.reserve(width);
    std::array<size_t, max_lanes> draft_lanes{};
    for (size_t n = 0; n < width; ++n) {
        const auto& lane = lanes[n];
        auto& session = *lane.session;
        auto& head = *session.mtp;
        const int row = static_cast<int>(2 * n);
        if (!finite[row] || !finite[row + 1]) {
            reject(n);
            continue;
        }
        const auto first = verified[row];
        const bool accepted = first == lane.draft1 && !session.stops(first);
        const int count = accepted ? 2 : 1;
        for (size_t i = 0; i < layers; ++i) {
            auto& cache = session.layers[i].dense;
            auto& mark = saved[i * width + n];
            if (!model.layers[i].linear) {
                cache.length = mark.length + count;
            } else if (!accepted) {
                cache.delta.conv_tail = std::move(mark.conv_tail);
                cache.delta.recurrent = std::move(mark.recurrent);
            }
        }
        auto& step = results[n];
        step.tokens[0] = first;
        step.tokens[1] = accepted ? verified[row + 1] : first;
        step.count = count;
        ++head.stats.verify_steps;
        head.stats.accepted += accepted;
        head.stats.committed += count;

        auto shortlist = head.shortlist;
        shortlist.commit({step.tokens, step.count}, lane.position + 1);
        next_shortlists.push_back(shortlist);

        // The incoming head has already folded its previous pending row with tok0.
        // Fold precisely the committed verification rows, including a terminal row.
        const auto& hidden = head.options.pre_norm_hidden ? x : normed;
        draft_lanes[drafts.size()] = n;
        drafts.push_back({&head, {qwen27_mtp::rows(hidden, row, row + count),
                                  Array(step.tokens, {count}, mx::uint32),
                                  mx::slice(all_positions, {row, 0}, {row + count, 3})},
                          shortlist.tier()});
        head.pending = qwen27_mtp::own_row(hidden, row + count - 1);
        head.pending_position = lane.position + count - 1;
        head.consumed = true;
    }

    ++mtp_batch_steps_by_width[width];
    if (drafts.empty()) {
        return;
    }
    auto proposals = qwen27_mtp::draft_lanes(w, qwen27_mtp::qwen27, model.rotary, drafts);
    std::vector<Array> roots{proposals};
    for (const auto& draft : drafts) {
        qwen27_mtp::retain(roots, *draft.state);
    }
    mx::eval(std::move(roots));
    const auto* tokens = proposals.data<uint32_t>();
    for (size_t n = 0; n < drafts.size(); ++n) {
        drafts[n].state->shortlist = next_shortlists[n];
        results[draft_lanes[n]].draft = tokens[n];
    }
}
