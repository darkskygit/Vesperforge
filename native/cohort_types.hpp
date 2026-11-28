#pragma once

#include <cstdint>

// Segments are ordered. The same session may appear more than once.
struct VfCohortSegment {
    void* session;
    const uint32_t* tokens;
    const int32_t* positions;
    uint32_t rows;
    uint32_t flags;
};

inline constexpr uint32_t vf_cohort_emit_seed = 1;
