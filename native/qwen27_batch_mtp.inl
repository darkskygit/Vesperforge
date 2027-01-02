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
    const auto embed_vocab = static_cast<uint32_t>(w.embedding_vocab(embedding_name));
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

// Verify 1 to 4 drafted sampled lanes with exact rejection sampling under Plan::EXACT.
void verify_qwen27_mtp_sampled_lanes(std::span<const SampledMtpLane> lanes,
                                     std::span<MtpStep> results) {
    constexpr size_t max_lanes = 4;
    const size_t width = lanes.size();
    if (width == 0 || width > max_lanes || results.size() != width || !lanes.front().session) {
        throw std::invalid_argument("Qwen27 sampled MTP batch requires 1 to 4 drafted sessions");
    }
    const auto& model = lanes.front().session->model;
    if (!model.dense_27b || mx::default_device() != mx::Device::gpu) {
        throw std::invalid_argument("sampled MTP verification requires Dense Qwen on GPU");
    }
    const auto& w = model.weights;
    const auto embed_vocab = static_cast<uint32_t>(w.embedding_vocab(embedding_name));
    const auto vocab = static_cast<uint32_t>(w.projection_rows(head_name));
    const size_t word_count = (static_cast<size_t>(vocab) + 31u) / 32u;

    std::vector<size_t> active;
    active.reserve(width);
    for (size_t n = 0; n < width; ++n) {
        const auto& lane = lanes[n];
        if (lane.max_rows < 2) {
            throw std::invalid_argument("Qwen27 MTP verification needs room for two rows");
        }
        if (!std::isfinite(lane.sample.temperature) || !(lane.sample.temperature > 0.0f) ||
            !std::isfinite(lane.sample.presence_penalty)) {
            throw std::invalid_argument("sampled MTP verification requires finite sampling parameters");
        }
        if ((lane.sample.flags & sampling::flag_mask) != 0) {
            throw std::invalid_argument("batched sampled MTP verification does not support external masks");
        }
        if (!lane.session || &lane.session->model != &model ||
            std::any_of(lanes.begin(), lanes.begin() + n,
                        [&](const SampledMtpLane& earlier) { return earlier.session == lane.session; })) {
            throw std::invalid_argument("invalid or repeated Qwen27 MTP batch session");
        }
        auto& head_opt = lane.session->mtp;
        if (!head_opt || !head_opt->valid || !head_opt->pending || !head_opt->consumed) {
            throw std::logic_error("MTP verification needs a drafted session");
        }
        if (lane.position < 0 || lane.position == INT32_MAX ||
            head_opt->pending_position != lane.position - 1) {
            throw std::invalid_argument("MTP verification position does not follow the head");
        }
        if (lane.tok0 >= embed_vocab || lane.draft1 >= embed_vocab) {
            throw std::invalid_argument("MTP verification token exceeds the vocabulary");
        }
        const bool has_seen =
            (lane.sample.flags & sampling::flag_seen) != 0 && lane.sample.presence_penalty != 0.0f;
        if (has_seen && (!lane.seen0 || lane.seen0_words != word_count)) {
            throw std::invalid_argument("sampling seen bitmap has the wrong number of words");
        }
        if (!head_opt->sampled_draft || head_opt->sampled_draft->token != lane.draft1 ||
            head_opt->sampled_draft->abs_pos != lane.sample.abs_pos) {
            head_opt->invalidate();
            results[n] = {{}, 0, UINT32_MAX};
            continue;
        }
        active.push_back(n);
    }
    if (active.empty()) {
        return;
    }
    if (active.size() == 1) {
        const auto& lane = lanes[active[0]];
        const bool has_seen =
            (lane.sample.flags & sampling::flag_seen) != 0 && lane.sample.presence_penalty != 0.0f;
        const std::span<const uint32_t> seen_span{lane.seen0, has_seen ? lane.seen0_words : 0};
        verify_mtp2_sampled(*lane.session, lane.tok0, lane.draft1, lane.position, lane.max_rows,
                            lane.sample, seen_span, results[active[0]], nullptr);
        ++mtp_batch_steps_by_width[1];
        return;
    }

    const size_t active_width = active.size();
    const int rows = static_cast<int>(2 * active_width);
    std::array<uint32_t, 2 * max_lanes> ids{};
    std::array<int32_t, 6 * max_lanes> position_rows{};
    std::vector<Array> q_probs;
    q_probs.reserve(active_width);
    using TrunkMark = decltype(lanes.front().session->capture_trunk());
    std::vector<TrunkMark> before_trunk;
    before_trunk.reserve(active_width);
    int max_past = 0;
    for (size_t a = 0; a < active_width; ++a) {
        const auto& lane = lanes[active[a]];
        ids[2 * a] = lane.tok0;
        ids[2 * a + 1] = lane.draft1;
        const auto p = lane.position;
        max_past = std::max(max_past, p);
        const size_t base = 6 * a;
        position_rows[base] = p;
        position_rows[base + 1] = p;
        position_rows[base + 2] = p;
        position_rows[base + 3] = p + 1;
        position_rows[base + 4] = p + 1;
        position_rows[base + 5] = p + 1;
        q_probs.push_back(lane.session->mtp->sampled_draft->q_probs);
        before_trunk.push_back(lane.session->capture_trunk());
    }

    const size_t layers = model.layers.size();
    const Array all_positions(position_rows.data(), mx::Shape{rows, 3}, mx::int32);
    auto x = embedding(w, {ids.data(), 2 * active_width}, {}, embedding_name, model.stream_count());
    if (x.dtype() != mx::bfloat16) {
        throw std::runtime_error("MTP verification requires BF16 activations");
    }

    struct Savepoint {
        std::optional<Array> conv_tail;
        std::optional<Array> recurrent;
        int length = 0;
    };
    std::vector<Savepoint> saved(layers * active_width);
    constexpr int eval_group = 8;
    qwen35::DecodeEvaluation pending(eval_group, layers, 2 * active_width,
                                    qwen27_verify_fence(layers, active_width, 2, max_past));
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
                if (active_width <= caches.size()) {
                    for (size_t a = 0; a < active_width; ++a) {
                        caches[a] = &lanes[active[a]].session->layers[i].dense.delta;
                    }
                    if (auto out = attention_detail::delta_state_rows(
                            w, name, projected, {caches.data(), active_width}, 2,
                            attention_detail::DeltaVariant::DenseQwen, fused_gdn,
                            [&](int a, int, const AttentionCache& row0) {
                                auto& mark = saved[i * active_width + static_cast<size_t>(a)];
                                mark.conv_tail = row0.conv_tail;
                                mark.recurrent = row0.recurrent;
                            })) {
                        return w.linear(*out, name + ".out_proj", true);
                    }
                }
                for (size_t a = 0; a < active_width; ++a) {
                    auto& cache = lanes[active[a]].session->layers[i].dense;
                    auto& mark = saved[i * active_width + a];
                    const int row = static_cast<int>(2 * a);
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
            for (size_t a = 0; a < active_width; ++a) {
                auto& session = *lanes[active[a]].session;
                auto& cache = session.layers[i].dense;
                saved[i * active_width + a].length = cache.length;
                pair_lanes[a] = {&cache, session.mtp->options.causal_pair_sdpa};
            }
            auto state = qwen35::full_state_pair_batch(
                w, name, projected, all_positions, {pair_lanes.data(), active_width}, model.rotary);
            return w.linear(state, name + ".o_proj", true);
        }, pre_norm ? &*pre_norm : nullptr, next_norm_w, true, 1);
        x = std::move(step_out.hidden);
        pre_norm = std::move(step_out.next_norm);
        if (pre_norm && layers > eval_group && i + 1 < layers && (i + 1) % eval_group == 0) {
            pending.keep(*pre_norm);
        }
        for (size_t a = 0; a < active_width; ++a) {
            pending.keep(lanes[active[a]].session->layers[i].dense);
        }
        pending.submit(i + 1, x);
    }

    auto normed = pre_norm ? std::move(*pre_norm)
                           : qwen35::norm(w, x, qwen35::norm_name);
    auto scores = w.linear(normed, head_name, true);
    if (scores.shape() != mx::Shape{rows, static_cast<int>(vocab)}) {
        for (size_t a = 0; a < active_width; ++a) {
            lanes[active[a]].session->restore_trunk(before_trunk[a]);
        }
        throw std::runtime_error("invalid MTP verification logits shape");
    }

    std::vector<sampling::Params> params0_list(active_width);
    std::vector<Array> r0_list;
    r0_list.reserve(active_width);
    for (size_t a = 0; a < active_width; ++a) {
        const auto& lane = lanes[active[a]];
        const bool has_seen =
            (lane.sample.flags & sampling::flag_seen) != 0 && lane.sample.presence_penalty != 0.0f;
        sampling::Params p0 = lane.sample;
        p0.flags &= ~sampling::flag_mask;
        if (!has_seen) {
            p0.flags &= ~sampling::flag_seen;
        }
        params0_list[a] = p0;
        const std::span<const uint32_t> seen0_span{lane.seen0, has_seen ? lane.seen0_words : 0};
        auto row0_scores = mx::slice(scores, {static_cast<int>(2 * a), 0},
                                     {static_cast<int>(2 * a + 1), static_cast<int>(vocab)});
        r0_list.push_back(sampling::rejection_verify_row0(
            row0_scores, q_probs[a], lane.draft1, p0, {}, seen0_span));
        pending.keep(r0_list.back());
    }
    pending.keep(x);
    pending.finish(scores, normed);

    const auto rollback_lane = [&](size_t a) {
        auto& session = *lanes[active[a]].session;
        session.restore_trunk(before_trunk[a]);
        session.mtp->invalidate();
        results[active[a]] = {{}, 0, UINT32_MAX};
    };

    std::array<bool, max_lanes> alive{};
    std::array<bool, max_lanes> accepted{};
    std::array<uint32_t, max_lanes> emitted0{};
    std::array<uint32_t, max_lanes> emitted1{};
    std::vector<std::vector<uint32_t>> seen1_bufs(active_width);
    std::vector<size_t> accepted_indices;
    std::vector<Array> r1_list;
    accepted_indices.reserve(active_width);
    r1_list.reserve(active_width);

    for (size_t a = 0; a < active_width; ++a) {
        const auto* r0_words = r0_list[a].data<uint32_t>();
        if (!r0_words[0]) {
            rollback_lane(a);
            continue;
        }
        alive[a] = true;
        emitted0[a] = r0_words[2];
        emitted1[a] = emitted0[a];
        const auto& lane = lanes[active[a]];
        accepted[a] = (r0_words[1] != 0u) && !lane.session->stops(emitted0[a]);
        if (accepted[a]) {
            sampling::Params p1 = params0_list[a];
            p1.abs_pos = lane.sample.abs_pos + 1u;
            const bool has_seen = (p1.flags & sampling::flag_seen) != 0;
            std::span<const uint32_t> seen1_span;
            if (has_seen) {
                seen1_bufs[a].assign(lane.seen0, lane.seen0 + lane.seen0_words);
                if ((lane.draft1 >> 5) < seen1_bufs[a].size()) {
                    seen1_bufs[a][lane.draft1 >> 5] |= 1u << (lane.draft1 & 31u);
                }
                seen1_span = seen1_bufs[a];
            }
            auto row1_scores = mx::slice(scores, {static_cast<int>(2 * a + 1), 0},
                                         {static_cast<int>(2 * a + 2), static_cast<int>(vocab)});
            r1_list.push_back(sampling::sample_readout(row1_scores, {&p1, 1}, {}, seen1_span));
            accepted_indices.push_back(a);
        }
    }
    if (!r1_list.empty()) {
        mx::eval(r1_list);
        for (size_t k = 0; k < accepted_indices.size(); ++k) {
            const size_t a = accepted_indices[k];
            const auto* r1_words = r1_list[k].data<uint32_t>();
            if (!r1_words[0]) {
                rollback_lane(a);
                alive[a] = false;
                accepted[a] = false;
                continue;
            }
            emitted1[a] = r1_words[1];
        }
    }

    struct NextDraft {
        size_t active_idx = 0;
        sampling::Params params{};
        std::vector<uint32_t> seen_next;
        int kv_len_before = 0;
        qwen27_mtp::Stats stats_before{};
    };
    std::vector<qwen27_mtp::DraftLane> drafts;
    std::vector<NextDraft> draft_meta;
    drafts.reserve(active_width);
    draft_meta.reserve(active_width);

    for (size_t a = 0; a < active_width; ++a) {
        if (!alive[a]) {
            continue;
        }
        const auto& lane = lanes[active[a]];
        auto& session = *lane.session;
        auto& head = *session.mtp;
        auto& result = results[active[a]];
        const int row = static_cast<int>(2 * a);
        const bool acc = accepted[a];
        const int count = acc ? 2 : 1;
        for (size_t i = 0; i < layers; ++i) {
            auto& cache = session.layers[i].dense;
            auto& mark = saved[i * active_width + a];
            if (!model.layers[i].linear) {
                cache.length = mark.length + count;
            } else if (!acc) {
                cache.delta.conv_tail = std::move(mark.conv_tail);
                cache.delta.recurrent = std::move(mark.recurrent);
            }
        }
        ++head.stats.verify_steps;
        head.sampled_draft.reset();
        if (acc) {
            ++head.stats.accepted;
            result.tokens[0] = lane.draft1;
            result.tokens[1] = emitted1[a];
            result.count = 2;
        } else {
            result.tokens[0] = emitted0[a];
            result.tokens[1] = emitted0[a];
            result.count = 1;
        }
        head.stats.committed += result.count;
        result.draft = UINT32_MAX;

        const auto& head_input = head.options.pre_norm_hidden ? x : normed;
        const int last = count - 1;
        const uint32_t last_emitted = result.tokens[last];
        if (session.stops(last_emitted) || result.count + 1u >= lane.max_rows) {
            if (count == 1) {
                head.pending = qwen27_mtp::own_row(head_input, row);
                head.pending_position = lane.position;
                head.consumed = false;
            } else {
                head.invalidate();
            }
            continue;
        }

        sampling::Params p_next = params0_list[a];
        p_next.abs_pos = lane.sample.abs_pos + static_cast<uint64_t>(count);
        NextDraft meta{};
        meta.active_idx = a;
        meta.params = p_next;
        meta.kv_len_before = head.kv.length;
        meta.stats_before = head.stats;
        if ((p_next.flags & sampling::flag_seen) != 0) {
            meta.seen_next = (count == 2)
                ? std::move(seen1_bufs[a])
                : std::vector<uint32_t>(lane.seen0, lane.seen0 + lane.seen0_words);
            if ((last_emitted >> 5) < meta.seen_next.size()) {
                meta.seen_next[last_emitted >> 5] |= 1u << (last_emitted & 31u);
            }
        }
        drafts.push_back({&head,
                          {qwen27_mtp::rows(head_input, row, row + count),
                           Array(result.tokens, {count}, mx::uint32),
                           mx::slice(all_positions, {row, 0}, {row + count, 3})},
                          qwen27_mtp::DraftTier::full});
        draft_meta.push_back(std::move(meta));
    }

    before_trunk.clear();
    saved.clear();
    ++mtp_batch_steps_by_width[active_width];
    if (drafts.empty()) {
        return;
    }

    auto draft_scores = drafts.size() == 1
        ? qwen27_mtp::draft_full_scores(w, qwen27_mtp::qwen27, model.rotary,
                                        *drafts[0].state, drafts[0].pairs)
        : qwen27_mtp::draft_full_scores_lanes(w, qwen27_mtp::qwen27, model.rotary, drafts);
    std::vector<sampling::SampleDraftResult> sampled_drafts;
    sampled_drafts.reserve(drafts.size());
    std::vector<Array> roots;
    roots.reserve(drafts.size() * 4);
    for (size_t k = 0; k < drafts.size(); ++k) {
        const auto& meta = draft_meta[k];
        const std::span<const uint32_t> seen_span =
            (meta.params.flags & sampling::flag_seen) != 0
                ? std::span<const uint32_t>(meta.seen_next)
                : std::span<const uint32_t>{};
        auto row_scores = drafts.size() == 1
            ? draft_scores
            : mx::slice(draft_scores, {static_cast<int>(k), 0},
                        {static_cast<int>(k + 1), static_cast<int>(vocab)});
        sampled_drafts.push_back(sampling::sample_draft_probs(row_scores, meta.params, {}, seen_span));
        roots.push_back(sampled_drafts.back().readout);
        roots.push_back(sampled_drafts.back().q_probs);
        qwen27_mtp::retain(roots, *drafts[k].state);
    }
    mx::eval(std::move(roots));

    for (size_t k = 0; k < drafts.size(); ++k) {
        const auto& meta = draft_meta[k];
        const size_t a = meta.active_idx;
        const size_t n = active[a];
        auto& head = *drafts[k].state;
        const auto* next_out = sampled_drafts[k].readout.data<uint32_t>();
        if (!next_out[0]) {
            head.kv.length = meta.kv_len_before;
            head.stats = meta.stats_before;
            head.invalidate();
            continue;
        }
        const uint32_t next_draft = next_out[1];
        const int last = static_cast<int>(results[n].count) - 1;
        const auto& head_input = head.options.pre_norm_hidden ? x : normed;
        head.pending = qwen27_mtp::own_row(head_input, static_cast<int>(2 * a) + last);
        head.pending_position = lanes[n].position + last;
        head.consumed = true;
        head.sampled_draft = qwen27_mtp::SampledDraft{
            std::move(sampled_drafts[k].q_probs), next_draft, meta.params.abs_pos};
        results[n].draft = next_draft;
    }
}
