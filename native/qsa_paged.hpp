#pragma once

#include "mlx/mlx.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vf::qsa_paged {

namespace mx = mlx::core;
using mx::array;

inline constexpr int page_rows = 32;
inline constexpr int heads = 2;
inline constexpr int dim = 256;
inline constexpr int pages_per_block = 8;
inline constexpr size_t row_bytes = dim * sizeof(uint16_t);
inline constexpr size_t plane_bytes = heads * page_rows * row_bytes;
inline constexpr size_t cell_bytes = 2 * plane_bytes;

struct alignas(16 * 1024) CellBuffer {
    uint8_t bytes[cell_bytes];
};

struct CellRequest {
    uint32_t block_index;
    uint32_t cell_index;
};

// Requests use zero-based block and cell indices. The provider fills one cell per output.
using FaultCellsFn = bool (*)(void*, const CellRequest*, size_t, uint8_t* const*);

class CellReadError : public std::runtime_error {
public:
    CellReadError() : std::runtime_error("QSA cold cell read failed") {}
};

inline array storage(int rows) {
    const mx::Shape shape{heads, rows, dim};
    return array(mx::allocator::malloc(heads * size_t(rows) * row_bytes), shape, mx::bfloat16);
}

inline void copy_plane(uint8_t* out, int out_rows, int out_start,
                       const uint8_t* in, int in_rows, int in_start, int count) {
    for (int h = 0; h < heads; ++h) {
        std::memcpy(out + (size_t(h) * out_rows + out_start) * row_bytes,
                    in + (size_t(h) * in_rows + in_start) * row_bytes, count * row_bytes);
    }
}

inline void write_cell(array& k, array& v, int row, const uint8_t* cell) {
    copy_plane(k.data<uint8_t>(), k.shape(1), row, cell, page_rows, 0, page_rows);
    copy_plane(v.data<uint8_t>(), v.shape(1), row, cell + plane_bytes, page_rows, 0, page_rows);
}

inline void read_cell(const array& k, const array& v, int row, uint8_t* cell) {
    copy_plane(cell, page_rows, 0, k.data<uint8_t>(), k.shape(1), row, page_rows);
    copy_plane(cell + plane_bytes, page_rows, 0, v.data<uint8_t>(), v.shape(1), row, page_rows);
}

class Pool {
    struct Slot {
        int page = -1;
        int written = 0;
        bool used = false;
        bool pinned = false;
    };

    static int capacity_rows(int pages) {
        if (pages <= 0 || pages > std::numeric_limits<int>::max() / page_rows) {
            throw std::invalid_argument("invalid QSA page pool capacity");
        }
        return pages * page_rows;
    }

public:
    struct Stats {
        uint64_t fault_calls = 0;
        uint64_t fault_cells = 0;
        uint64_t hit_pages = 0;
        uint64_t evictions = 0;
        uint64_t pool_grows = 0;
        uint64_t promoted_pages = 0;
        uint64_t fault_ns = 0;
    };

    Pool(int pages, int length, uint32_t layer, FaultCellsFn fault, std::shared_ptr<void> context)
        : keys(storage(capacity_rows(pages))), values(storage(capacity_rows(pages))),
          cold_pages_(std::max(length, 0) / page_rows), layer_(layer), fault_(fault), context_(std::move(context)),
          table_(cold_pages_, -1), slots_(pages) {
        if (!fault || length < 0 || length % page_rows != 0) {
            throw std::invalid_argument("invalid QSA cold prefix");
        }
    }

    struct Append {
        Pool* pool;
        const array& keys;
        const array& values;
        int past;
        bool written = false;
    };

    array keys;
    array values;
    int saved_capacity = 0;  // Logical capacity recorded by the snapshot.

    const Stats& stats() const { return stats_; }
    int slot_capacity() const { return static_cast<int>(slots_.size()); }
    size_t allocated_bytes() const { return slots_.size() * cell_bytes; }
    int cold_pages() const { return cold_pages_; }

    void validate_promote_cold(int new_cold_pages) const {
        if (new_cold_pages < cold_pages_ || new_cold_pages % pages_per_block != 0 ||
            new_cold_pages > static_cast<int>(table_.size())) {
            throw std::invalid_argument("invalid QSA cold promotion");
        }
        for (int p = cold_pages_; p < new_cold_pages; ++p) {
            const int slot = table_[p];
            if (slot < 0 || slots_[slot].page != p || slots_[slot].written != page_rows) {
                throw std::logic_error("QSA page is not resident or complete for cold promotion");
            }
        }
    }

    void promote_cold(int new_cold_pages) {
        validate_promote_cold(new_cold_pages);
        if (new_cold_pages == cold_pages_) return;
        stats_.promoted_pages += static_cast<uint64_t>(new_cold_pages - cold_pages_);
        cold_pages_ = new_cold_pages;
    }

    bool fits(std::span<const int> sorted_pages) const {
        const auto cold = std::lower_bound(sorted_pages.begin(), sorted_pages.end(), cold_pages_) - sorted_pages.begin();
        const auto dirty = static_cast<int>(table_.size()) - cold_pages_;
        return cold <= slot_capacity() - dirty;
    }

    bool decode_room(int end, int max_selected_cold_pages) const {
        const int pages = end / page_rows + (end % page_rows != 0);
        const int dirty = std::max(pages - cold_pages_, 0);
        return dirty + std::min(cold_pages_, max_selected_cold_pages) <= slot_capacity();
    }

    int physical_row(int token) const {
        return table_[token / page_rows] * page_rows + token % page_rows;
    }

    int physical_page(int page) const {
        return page >= 0 && page < static_cast<int>(table_.size()) ? table_[page] : -1;
    }

    // Rollback drops only appended pages. A slot retains its written watermark until reused.
    void truncate(int new_length) {
        if (new_length < cold_pages_ * page_rows) {
            throw std::invalid_argument("cannot truncate QSA page pool into cold prefix");
        }
        const int end = new_length / page_rows + (new_length % page_rows != 0);
        for (int page = end; page < static_cast<int>(table_.size()); ++page) {
            if (const int slot = table_[page]; slot >= 0) {
                slots_[slot].page = -1;
            }
        }
        if (end < static_cast<int>(table_.size())) table_.resize(end);
    }

    // The K/V projections and logical selections are independent graph roots.
    // Evaluate them together before mutating any physical slot.
    static void evaluate(std::vector<array> roots, std::span<Append> appends) {
        const auto first_kv = roots.size();
        for (const auto& append : appends) {
            if (append.pool && !append.written) {
                roots.push_back(mx::contiguous(append.keys));
                roots.push_back(mx::contiguous(append.values));
            }
        }
        mx::eval(roots);
        size_t next = first_kv;
        for (auto& append : appends) {
            if (append.pool && !append.written) {
                append.pool->append_evaluated(roots[next], roots[next + 1], append.past);
                append.written = true;
                next += 2;
            }
        }
    }

    void append(const array& k, const array& v, int past) {
        Append pending{this, k, v, past};
        evaluate({}, std::span(&pending, 1));
    }

    // Both projections must be contiguous and available to the host.
    void append_evaluated(const array& key, const array& value, int past) {
        const int rows = key.shape(1);
        if (past < cold_pages_ * page_rows || key.shape() != mx::Shape{heads, rows, dim} ||
            value.shape() != key.shape() || key.dtype() != mx::bfloat16 || value.dtype() != mx::bfloat16 ||
            rows <= 0 || past > std::numeric_limits<int>::max() - rows) {
            throw std::invalid_argument("invalid paged QSA append");
        }
        truncate(past);
        std::vector<int> pages;
        for (int page = past / page_rows; page <= (past + rows - 1) / page_rows; ++page) {
            pages.push_back(page);
        }
        acquire(pages, true, past % page_rows);
        for (int i = 0; i < rows;) {
            const int offset = (past + i) % page_rows;
            const int take = std::min(rows - i, page_rows - offset);
            const int destination = physical_row(past + i);
            copy_plane(keys.data<uint8_t>(), keys.shape(1), destination, key.data<uint8_t>(), rows, i, take);
            copy_plane(values.data<uint8_t>(), values.shape(1), destination, value.data<uint8_t>(), rows, i, take);
            auto& slot = slots_[destination / page_rows];
            slot.written = std::max(slot.written, offset + take);
            i += take;
        }
    }

    // Pin the selection during admission. The caller submits its reads before another admission.
    // Slot reuse fences those submitted reads on the default device stream.
    std::vector<array> remap(std::span<const array> selections, int length, std::span<Append> appends = {}) {
        std::vector<array> ready;
        ready.reserve(selections.size());
        for (const auto& selection : selections) ready.push_back(mx::contiguous(selection));
        evaluate(ready, appends);
        remap_evaluated(ready, length);
        return ready;
    }

    // Selections must be contiguous and available to the host.
    void remap_evaluated(std::span<array> selections, int length) {
        std::vector<int> pages;
        for (const auto& selection : selections) {
            if (selection.dtype() != mx::int32) throw std::invalid_argument("QSA indices must be signed 32-bit");
            const auto* tokens = selection.data<int32_t>();
            for (size_t i = 0; i < selection.size(); ++i) {
                if (tokens[i] < 0 || tokens[i] >= length) {
                    throw std::out_of_range("QSA token is outside the logical cache");
                }
                pages.push_back(tokens[i] / page_rows);
            }
        }
        fault_pages(std::move(pages));
        for (auto& selection : selections) {
            const auto* tokens = selection.data<int32_t>();
            std::vector<int32_t> mapped(selection.size());
            std::transform(tokens, tokens + selection.size(), mapped.begin(),
                           [this](int t) { return physical_row(t); });
            selection = array(mapped.data(), selection.shape(), mx::int32);
        }
    }

    array remap(const array& selection, int length, std::span<Append> appends = {}) {
        return remap(std::span(&selection, 1), length, appends).front();
    }

    void fault_pages(std::vector<int> pages) {
        std::sort(pages.begin(), pages.end());
        pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
        acquire(pages, false, 0);
    }

private:
    void acquire(std::span<const int> pages, bool append, int first_offset) {
        std::vector<int> missing;
        std::vector<CellRequest> requests;
        bool fence = false;
        for (const int page : pages) {
            const int slot = physical_page(page);
            if (slot >= 0) {
                if (!append) ++stats_.hit_pages;
                fence |= append && slots_[slot].written > first_offset;
            } else {
                if (!append) {
                    if (page < 0 || page >= cold_pages_) {
                        throw std::logic_error("QSA append page is missing");
                    }
                    requests.push_back({uint32_t(page / pages_per_block),
                                        layer_ * pages_per_block + uint32_t(page % pages_per_block)});
                }
                missing.push_back(page);
            }
            first_offset = 0;
        }

        std::unique_ptr<CellBuffer[]> cells;
        if (!requests.empty()) {
            const auto t0 = std::chrono::steady_clock::now();
            cells = std::make_unique_for_overwrite<CellBuffer[]>(requests.size());
            std::vector<uint8_t*> outputs;
            outputs.reserve(requests.size());
            for (size_t i = 0; i < requests.size(); ++i) outputs.push_back(cells[i].bytes);
            const bool ok = fault_(context_.get(), requests.data(), requests.size(), outputs.data());
            if (!ok) {
                throw CellReadError();
            }
            const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0).count();
            stats_.fault_ns += static_cast<uint64_t>(std::max<int64_t>(0, elapsed));
            ++stats_.fault_calls;
            stats_.fault_cells += requests.size();
        }

        // Pin hits and the chosen victims during the bounded clock sweep.
        std::vector<int> victims;
        victims.reserve(missing.size());
        const size_t capacity = slots_.size();
        for (size_t scan = 0; scan < 2 * capacity && victims.size() < missing.size(); ++scan) {
            const int i = static_cast<int>(clock_);
            clock_ = (clock_ + 1) % capacity;
            auto& slot = slots_[i];
            if (slot.pinned || (slot.page >= 0 && (slot.page >= cold_pages_ ||
                std::binary_search(pages.begin(), pages.end(), slot.page)))) {
                continue;
            }
            if (slot.used && slot.page >= 0) {
                slot.used = false;
                continue;
            }
            victims.push_back(i);
            slot.pinned = true;
            fence |= slot.written != 0;
        }
        for (const int i : victims) slots_[i].pinned = false;
        const size_t extra = missing.size() - victims.size();
        if (extra) {
            constexpr size_t max_pages = std::numeric_limits<int>::max() / page_rows;
            if (extra > max_pages - capacity) throw std::length_error("QSA page pool exceeds array dimensions");
            const auto target = capacity + extra;
            const int new_rows = capacity_rows(static_cast<int>(target));
            auto grown_keys = storage(new_rows);
            auto grown_values = storage(new_rows);
            mx::synchronize();
            const int old_rows = keys.shape(1);
            copy_plane(grown_keys.data<uint8_t>(), new_rows, 0, keys.data<uint8_t>(), old_rows, 0, old_rows);
            copy_plane(grown_values.data<uint8_t>(), new_rows, 0, values.data<uint8_t>(), old_rows, 0, old_rows);
            slots_.resize(target);
            keys = std::move(grown_keys);
            values = std::move(grown_values);
            for (size_t i = 0; i < extra; ++i) victims.push_back(static_cast<int>(capacity + i));
            ++stats_.pool_grows;
            fence = false;
        }
        if (append && !pages.empty() && pages.back() >= static_cast<int>(table_.size())) {
            table_.resize(size_t(pages.back()) + 1, -1);
        }
        if (fence) {
            if (!requests.empty()) {
                const auto t0 = std::chrono::steady_clock::now();
                mx::synchronize();
                const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - t0).count();
                stats_.fault_ns += static_cast<uint64_t>(std::max<int64_t>(0, elapsed));
            } else {
                mx::synchronize();
            }
        }
        for (size_t n = 0; n < victims.size(); ++n) {
            const int i = victims[n];
            auto& slot = slots_[i];
            if (slot.page >= 0) {
                table_[slot.page] = -1;
                ++stats_.evictions;
            }
            slot = {missing[n], 0, true, false};
            table_[slot.page] = i;
            if (!append) {
                write_cell(keys, values, i * page_rows, cells[n].bytes);
                slot.written = page_rows;
            }
        }
        for (const int page : pages) slots_[table_[page]].used = true;
    }

    int cold_pages_;
    const uint32_t layer_;
    const FaultCellsFn fault_;
    const std::shared_ptr<void> context_;
    std::vector<int> table_;
    std::vector<Slot> slots_;
    size_t clock_ = 0;
    Stats stats_{};
};

} // namespace vf::qsa_paged
